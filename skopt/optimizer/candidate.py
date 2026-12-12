"""Candidate bookkeeping for resumable optimization sessions.

An optimization session driven by :class:`skopt.optimizer.Optimizer` hands
out candidate points through ``ask`` and receives objective values through
``tell``.  When the loop is distributed over several worker processes or can
be interrupted between ``ask`` and ``tell``, every candidate needs a stable
identity and an explicit lifecycle state so that the session can be resumed
from disk without losing, duplicating or misclassifying work.

A :class:`Candidate` is that identity.  Its status is one of:

- :data:`CandidateStatus.PENDING` -- the point has been suggested but no
  result has been recorded yet,
- :data:`CandidateStatus.COMPLETED` -- an objective value was recorded,
- :data:`CandidateStatus.FAILED` -- the evaluation was cancelled or failed
  before a value could be produced; the point itself was never evaluated.

Candidate objects are plain, picklable data containers so that they survive
process restarts unchanged and can be written to a checkpoint together with
the rest of the session state.
"""


class CandidateStatus(object):
    """Lifecycle states of an optimization candidate.

    The constants are plain strings on purpose: they remain readable in
    serialized checkpoints and stable across class reloads.
    """

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"

    ALL = (PENDING, COMPLETED, FAILED)


class Candidate(object):
    """A single candidate point with a stable identity.

    Parameters
    ----------
    id : int
        Unique, never reused identifier of the candidate within a session.

    x : list
        Point of the search space at which the objective should be evaluated.

    status : str, default: :data:`CandidateStatus.PENDING`
        Current lifecycle state, one of :class:`CandidateStatus`.

    y : scalar or None
        Objective value recorded for the candidate.  ``None`` while the
        candidate is pending or failed, set to the value handed to ``tell``
        once completed.
    """

    def __init__(self, id, x, status=CandidateStatus.PENDING, y=None):
        self.id = id
        self.x = list(x)
        self.status = status
        self.y = y

    @property
    def is_pending(self):
        return self.status == CandidateStatus.PENDING

    @property
    def is_completed(self):
        return self.status == CandidateStatus.COMPLETED

    @property
    def is_failed(self):
        return self.status == CandidateStatus.FAILED

    def mark_completed(self, y):
        """Record the objective value and close the candidate successfully."""
        self.status = CandidateStatus.COMPLETED
        self.y = y

    def mark_failed(self):
        """Mark the candidate as cancelled/failed without a value."""
        self.status = CandidateStatus.FAILED
        self.y = None

    def to_dict(self):
        """Return a plain ``dict`` representation used by checkpoints."""
        return {"id": self.id, "x": list(self.x),
                "status": self.status, "y": self.y}

    @classmethod
    def from_dict(cls, data):
        """Rebuild a candidate from its :meth:`to_dict` representation."""
        candidate = cls(id=data["id"], x=list(data["x"]),
                        status=data["status"], y=data.get("y"))
        if candidate.status not in CandidateStatus.ALL:
            raise ValueError("Unknown candidate status %r" % candidate.status)
        return candidate

    def __repr__(self):
        return "Candidate(id={0}, status={1!r}, x={2!r})".format(
            self.id, self.status, self.x)
