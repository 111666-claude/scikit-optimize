"""Identity-aware, persistent optimization sessions.

The :class:`Optimizer` only knows a strictly ordered stream of
``ask()`` / ``tell()`` calls. When several worker processes claim
candidates in parallel and return their results out of order, that
stream is no longer sufficient: a result cannot be associated with the
candidate it belongs to, a late result can be applied twice and a
cancelled candidate cannot be told apart from one that simply has not
finished yet.

:class:`OptimizerSession` wraps an :class:`Optimizer` and adds a ledger
of candidates with stable identities and explicit states on top of it.

* Every candidate receives a unique, monotonically increasing integer
  id at claim time (see :meth:`OptimizerSession.claim`).
* A candidate accepts exactly one terminal result. A second
  submission, or a submission for a candidate that was failed or
  cancelled, raises :class:`SessionStateError`; the stored result is
  never overwritten.
* Results may arrive in any order. They are buffered in the ledger and
  forwarded to the wrapped optimizer in claim-id order by
  :meth:`OptimizerSession._drain`, so the optimizer's observations,
  best value and next suggestion depend only on the claims and their
  outcomes -- never on network arrival order.
* Failed and cancelled candidates stay auditable in the ledger but are
  skipped while draining, so they never enter the optimizer's
  completed history (``Xi`` / ``yi``).
* When constructed with ``path``, every state change is persisted
  atomically to that file and guarded by a cross-process lock. A
  crashed or long-lived worker can resume with :func:`load_session`
  and continue scheduling with the same state a single process would
  have reached.

The wrapped optimizer's :meth:`~Optimizer.ask` and :meth:`~Optimizer.tell`
entry points are exposed unchanged as :meth:`OptimizerSession.ask` and
:meth:`OptimizerSession.tell`; candidates claimed through the plain
``ask``/``tell`` flow do not participate in the ledger.
"""

import os
import pickle
import tempfile
import threading

from .optimizer import Optimizer
from .utils import check_x_in_space


# Candidate lifecycle states.
PENDING = "pending"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"

# Terminal states: a candidate in one of these accepts no further
# transitions.
TERMINAL_STATES = frozenset((COMPLETED, FAILED, CANCELLED))

# Version of the on-disk format produced by :meth:`OptimizerSession.save`.
_SESSION_FORMAT_VERSION = 1


class SessionError(Exception):
    """Base class for errors raised by :class:`OptimizerSession`."""


class UnknownCandidateError(SessionError):
    """Raised when an operation references an unknown candidate id."""


class SessionStateError(SessionError):
    """Raised when a candidate transition is not allowed in its state."""


class _FileLock(object):
    """Advisory cross-process lock, re-entrant within one process.

    A :class:`threading.RLock` serializes threads sharing the session;
    an ``fcntl`` exclusive lock on ``<path>.lock`` serializes separate
    processes. On platforms without ``fcntl`` only the in-process lock
    is used.
    """

    def __init__(self, path):
        self._path = str(path)
        self._thread_lock = threading.RLock()
        self._held = 0
        self._fh = None

    def __enter__(self):
        self._thread_lock.acquire()
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX platform
            self._held += 1
            return self

        if self._held == 0:
            # The lock file lives next to the state file and is reused
            # across processes; it is never removed while a lock is
            # held.
            directory = os.path.dirname(os.path.abspath(self._path))
            if not os.path.isdir(directory):
                os.makedirs(directory)
            self._fh = open(self._path + ".lock", "a+")
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        self._held += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX platform
            self._held -= 1
            self._thread_lock.release()
            return False

        self._held -= 1
        if self._held == 0:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None
        self._thread_lock.release()
        return False


class Candidate(object):
    """Record of a single claimed candidate.

    Attributes
    ----------
    id : int
        Unique, monotonically increasing identifier assigned at claim
        time.

    x : list
        Point in the search space returned by ``Optimizer.ask``.

    state : str
        One of :data:`PENDING`, :data:`COMPLETED`, :data:`FAILED` or
        :data:`CANCELLED`.

    y : object or None
        Objective value handed to :meth:`OptimizerSession.submit`. Only
        set for completed candidates; ``None`` otherwise.

    error : object or None
        Optional failure information handed to
        :meth:`OptimizerSession.fail`.

    applied : bool
        Whether the completed result has already been forwarded to the
        wrapped optimizer. Always ``False`` for non-completed
        candidates.
    """

    __slots__ = ("id", "x", "state", "y", "error", "applied")

    def __init__(self, candidate_id, x):
        self.id = candidate_id
        self.x = x
        self.state = PENDING
        self.y = None
        self.error = None
        self.applied = False

    def to_dict(self):
        """Return a JSON-serialisable view of the record."""
        return {
            "id": self.id,
            "x": self.x,
            "state": self.state,
            "y": self.y,
            "error": self.error,
            "applied": self.applied,
        }

    def __repr__(self):
        return ("Candidate(id={0.id!r}, state={0.state!r}, "
                "applied={0.applied!r})".format(self))


class OptimizerSession(object):
    """An :class:`Optimizer` with an identity-aware candidate ledger.

    Parameters
    ----------
    dimensions, base_estimator, n_random_starts, n_initial_points, \
            initial_point_generator, n_jobs, acq_func, acq_optimizer, \
            random_state, model_queue_size, acq_func_kwargs, \
            acq_optimizer_kwargs
        See :class:`skopt.Optimizer`. All arguments are forwarded
        unchanged.

    path : str, pathlib.Path or None, default: None
        If given, the full session state (ledger plus wrapped
        optimizer) is persisted to this file after every mutation and
        can later be resumed with :func:`load_session`. Two independent
        sessions must use two different files. ``None`` creates an
        in-memory session without any on-disk state.
    """

    def __init__(self, dimensions, base_estimator="gp",
                 n_random_starts=None, n_initial_points=10,
                 initial_point_generator="random",
                 n_jobs=1, acq_func="gp_hedge",
                 acq_optimizer="auto",
                 random_state=None,
                 model_queue_size=None,
                 acq_func_kwargs=None,
                 acq_optimizer_kwargs=None,
                 path=None):
        self.optimizer = Optimizer(
            dimensions, base_estimator=base_estimator,
            n_random_starts=n_random_starts,
            n_initial_points=n_initial_points,
            initial_point_generator=initial_point_generator,
            n_jobs=n_jobs, acq_func=acq_func,
            acq_optimizer=acq_optimizer,
            random_state=random_state,
            model_queue_size=model_queue_size,
            acq_func_kwargs=acq_func_kwargs,
            acq_optimizer_kwargs=acq_optimizer_kwargs)

        # candidate id -> Candidate; ids are handed out in increasing
        # order, so sorted keys are always the claim order.
        self._candidates = {}
        self._next_id = 0
        self.path = None if path is None else str(path)
        self._lock = (_FileLock(self.path) if self.path is not None
                      else threading.RLock())

        if self.path is not None and os.path.exists(self.path):
            raise FileExistsError(
                "Session state file already exists: {0!r}. Resume it "
                "with skopt.load_session() instead of overwriting it."
                .format(self.path))

    # ------------------------------------------------------------------
    # locking and persistence
    # ------------------------------------------------------------------
    def _synchronize(self):
        """Run a mutation under the session lock.

        For a persistent session the on-disk state is reloaded once the
        lock is held, so a worker that loaded a stale snapshot before
        waiting for the lock never overwrites changes another process
        committed in the meantime. The new state is saved atomically
        before the lock is released. In-memory sessions are only
        guarded by a thread lock.
        """
        return _Synchronized(self)

    def _refresh(self):
        """Replace in-memory state with the state stored on disk."""
        if self.path is None or not os.path.exists(self.path):
            return
        with open(self.path, "rb") as fh:
            state = pickle.load(fh)
        if state.get("version") != _SESSION_FORMAT_VERSION:
            raise SessionError(
                "Unsupported session format version: {0!r}"
                .format(state.get("version")))
        self.optimizer = state["optimizer"]
        self._candidates = state["candidates"]
        self._next_id = state["next_id"]

    def _to_state(self):
        return {
            "version": _SESSION_FORMAT_VERSION,
            "next_id": self._next_id,
            "candidates": self._candidates,
            "optimizer": self.optimizer,
        }

    @staticmethod
    def _from_state(state, path):
        if state.get("version") != _SESSION_FORMAT_VERSION:
            raise SessionError(
                "Unsupported session format version: {0!r}"
                .format(state.get("version")))
        session = OptimizerSession.__new__(OptimizerSession)
        session.optimizer = state["optimizer"]
        session._candidates = state["candidates"]
        session._next_id = state["next_id"]
        session.path = path
        session._lock = (_FileLock(path) if path is not None
                         else threading.RLock())
        return session

    def save(self):
        """Persist the session state atomically.

        Does nothing for an in-memory session (``path=None``). The
        write goes to a temporary file in the same directory and is
        then moved into place, so a crashed write can never leave a
        truncated state file behind.
        """
        if self.path is None:
            return
        directory = os.path.dirname(os.path.abspath(self.path))
        fd, tmp_path = tempfile.mkstemp(prefix=".session-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(self._to_state(), fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    # ------------------------------------------------------------------
    # candidate ledger
    # ------------------------------------------------------------------
    @property
    def candidates(self):
        """All candidate records, in claim (id) order.

        For a persistent session the view is refreshed from disk first,
        so it also reflects changes committed by other processes.
        """
        with self._lock:
            self._refresh()
            return [self._candidates[cid]
                    for cid in sorted(self._candidates)]

    def get_candidate(self, candidate_id):
        """Return the :class:`Candidate` record for ``candidate_id``.

        Raises :class:`UnknownCandidateError` if the id is unknown.
        """
        with self._lock:
            self._refresh()
            try:
                return self._candidates[candidate_id]
            except KeyError:
                raise UnknownCandidateError(
                    "Unknown candidate id: {0!r}".format(candidate_id))

    def _require_pending(self, candidate_id):
        candidate = self._candidates[candidate_id]
        if candidate.state in TERMINAL_STATES:
            raise SessionStateError(
                "Candidate {0!r} is already in terminal state {1!r}; "
                "its result can only be submitted once."
                .format(candidate_id, candidate.state))
        return candidate

    # ------------------------------------------------------------------
    # worker-facing operations
    # ------------------------------------------------------------------
    def claim(self, n_points=None, strategy="cl_min"):
        """Claim one or several new candidates.

        Each call advances the wrapped optimizer exactly like the
        matching :meth:`Optimizer.ask` call and registers the returned
        points as :data:`PENDING` candidates with fresh ids.

        Parameters
        ----------
        n_points : int or None, default: None
            Forwarded to :meth:`Optimizer.ask`.

        strategy : str, default: "cl_min"
            Forwarded to :meth:`Optimizer.ask`; ignored when
            ``n_points`` is None.

        Returns
        -------
        candidates : Candidate or list of Candidate
            A single :class:`Candidate` when ``n_points`` is None,
            otherwise a list of ``n_points`` candidates in claim
            order.
        """
        with self._synchronize():
            single = n_points is None
            points = self.optimizer.ask(n_points=n_points,
                                        strategy=strategy)
            if single:
                points = [points]

            claimed = []
            for x in points:
                candidate = Candidate(self._next_id, x)
                self._candidates[self._next_id] = candidate
                self._next_id += 1
                claimed.append(candidate)

            self.save()
            return claimed[0] if single else claimed

    def submit(self, candidate_id, y):
        """Submit the objective value of a candidate.

        The result is stored on the candidate and forwarded to the
        wrapped optimizer in claim-id order by :meth:`_drain`. A
        candidate can only be completed once; duplicate submissions or
        submissions for failed/cancelled candidates raise
        :class:`SessionStateError`.

        Parameters
        ----------
        candidate_id : int
            Id returned by :meth:`claim`.

        y : scalar or tuple
            Objective value in the same format accepted by
            :meth:`Optimizer.tell`.

        Returns
        -------
        result : OptimizeResult or None
            The optimizer's result after draining every candidate that
            became applicable, including this one if no lower-id
            candidate is still pending. ``None`` when no observation
            has been applied yet.
        """
        with self._synchronize():
            try:
                candidate = self._require_pending(candidate_id)
            except KeyError:
                raise UnknownCandidateError(
                    "Unknown candidate id: {0!r}".format(candidate_id))
            # Validate through the same checks as Optimizer.tell() so
            # invalid values fail at submission time rather than during
            # an unrelated later drain.
            check_x_in_space(candidate.x, self.optimizer.space)
            self.optimizer._check_y_is_valid(candidate.x, y)
            candidate.state = COMPLETED
            candidate.y = y
            self._drain()
            self.save()
            return self._result()

    def fail(self, candidate_id, error=None):
        """Mark a candidate as failed without completing it.

        Failed candidates remain in the ledger for auditing but are
        never forwarded to the wrapped optimizer, so they do not appear
        in its completed history.

        Parameters
        ----------
        candidate_id : int
            Id returned by :meth:`claim`.

        error : object, optional
            Any JSON-friendly description of the failure (exception
            message, error code, ...), stored on the candidate record.

        Returns
        -------
        result : OptimizeResult or None
            The optimizer's result after draining.
        """
        with self._synchronize():
            try:
                candidate = self._require_pending(candidate_id)
            except KeyError:
                raise UnknownCandidateError(
                    "Unknown candidate id: {0!r}".format(candidate_id))
            candidate.state = FAILED
            candidate.error = error
            self._drain()
            self.save()
            return self._result()

    def cancel(self, candidate_id):
        """Cancel a pending candidate.

        Cancelled candidates remain in the ledger for auditing but are
        never forwarded to the wrapped optimizer, so they do not appear
        in its completed history and scheduling continues with the
        remaining candidates.

        Parameters
        ----------
        candidate_id : int
            Id returned by :meth:`claim`.

        Returns
        -------
        result : OptimizeResult or None
            The optimizer's result after draining.
        """
        with self._synchronize():
            try:
                candidate = self._require_pending(candidate_id)
            except KeyError:
                raise UnknownCandidateError(
                    "Unknown candidate id: {0!r}".format(candidate_id))
            candidate.state = CANCELLED
            self._drain()
            self.save()
            return self._result()

    def _drain(self):
        """Forward applicable completed candidates in claim-id order.

        Candidates are processed from the lowest id upwards. A pending
        candidate blocks every later candidate, because applying a
        higher-id observation before a lower-id one would make the
        optimizer's state depend on submission order. Failed and
        cancelled candidates are skipped. Completed candidates whose
        turn has come are told to the wrapped optimizer exactly once.
        """
        for candidate_id in sorted(self._candidates):
            candidate = self._candidates[candidate_id]
            if candidate.state == PENDING:
                break
            if candidate.state != COMPLETED or candidate.applied:
                continue
            # The public tell() performs input validation and the same
            # transformations a single-process caller would get.
            self.optimizer.tell(candidate.x, candidate.y)
            candidate.applied = True

    def _result(self):
        """Current optimizer result, or None before the first
        observation has been applied.

        ``Optimizer.get_result()`` itself does not support an empty
        history, so mutation methods use this helper instead of failing
        when a submission is still blocked by a lower-id pending
        candidate.
        """
        if not self.optimizer.Xi:
            return None
        return self.optimizer.get_result()

    # ------------------------------------------------------------------
    # inspection and passthrough entry points
    # ------------------------------------------------------------------
    @property
    def completed_candidates(self):
        """Candidates whose result reached the wrapped optimizer."""
        return [c for c in self.candidates if c.applied]

    @property
    def pending_candidates(self):
        """Candidates that have not reached a terminal state yet."""
        return [c for c in self.candidates if c.state == PENDING]

    @property
    def failed_candidates(self):
        """Candidates marked with :meth:`fail`, in claim order."""
        return [c for c in self.candidates if c.state == FAILED]

    @property
    def cancelled_candidates(self):
        """Candidates marked with :meth:`cancel`, in claim order."""
        return [c for c in self.candidates if c.state == CANCELLED]

    def get_result(self):
        """Return the wrapped optimizer's current result.

        Failed and cancelled candidates are absent by construction,
        because they are never told to the optimizer.
        """
        with self._lock:
            self._refresh()
            return self.optimizer.get_result()

    def to_audit_dict(self):
        """Return a JSON-serialisable snapshot of the whole ledger.

        Useful for auditing failed and cancelled candidates without
        unpickling the optimizer state.
        """
        with self._lock:
            self._refresh()
            return {
                "version": _SESSION_FORMAT_VERSION,
                "path": self.path,
                "next_id": self._next_id,
                "candidates": [c.to_dict() for c in self.candidates],
            }

    def ask(self, *args, **kwargs):
        """Passthrough to :meth:`Optimizer.ask`.

        Behaviour and numerical results are identical to calling
        :meth:`Optimizer.ask` directly. Points obtained here are not
        registered in the ledger; use :meth:`claim` for identity-aware
        scheduling. On a persistent session the call is serialized and
        persisted like any other mutation.
        """
        with self._synchronize():
            x = self.optimizer.ask(*args, **kwargs)
            self.save()
            return x

    def tell(self, *args, **kwargs):
        """Passthrough to :meth:`Optimizer.tell`.

        Behaviour and numerical results are identical to calling
        :meth:`Optimizer.tell` directly. On a persistent session the
        call is serialized and persisted like any other mutation.
        """
        with self._synchronize():
            result = self.optimizer.tell(*args, **kwargs)
            self.save()
            return result


class _Synchronized(object):
    """Context manager: take the session lock and refresh disk state."""

    def __init__(self, session):
        self._session = session

    def __enter__(self):
        self._session._lock.__enter__()
        self._session._refresh()
        return self._session

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._session._lock.__exit__(exc_type, exc_val, exc_tb)


def load_session(path):
    """Resume a session previously persisted by :meth:`OptimizerSession.save`.

    Parameters
    ----------
    path : str or pathlib.Path
        State file given as ``path`` when constructing the session.

    Returns
    -------
    session : OptimizerSession
        The restored session, including its ledger and the full
        optimizer state (random state, observations and models).
    """
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            "No session state file found at: {0!r}".format(path))
    with open(path, "rb") as fh:
        state = pickle.load(fh)
    return OptimizerSession._from_state(state, path)
