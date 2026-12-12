"""
=====================================================
Parallel optimization with candidate identities
=====================================================

.. currentmodule:: skopt

Introduction
============

The plain :class:`Optimizer` ``ask`` / ``tell`` API assumes that every
result is handed back in the same order the points were requested. When
work runs on a cluster, that assumption breaks: workers finish at
different times, a worker can fail and a running task can be cancelled.
A result then needs to be associated with the candidate it belongs to
rather than with its arrival time.

:class:`OptimizerSession` wraps an :class:`Optimizer` and gives every
claimed candidate a unique identity:

1. :meth:`~OptimizerSession.claim` returns one or several candidates,
   each carrying a unique integer ``id`` and the point to evaluate.
2. Workers submit results with :meth:`~OptimizerSession.submit` in any
   order, or mark a candidate :meth:`~OptimizerSession.fail` /
   :meth:`~OptimizerSession.cancel`.
3. Results are forwarded to the underlying optimizer in claim-id order,
   so the best value and the next suggestion never depend on which
   network packet happens to arrive first.
4. Each candidate contributes exactly once; failed and cancelled
   candidates stay auditable but never enter the completed history.
5. With ``path`` set, the whole session is persisted after every
   mutation and can be resumed with :func:`load_session`, even from a
   different process.
"""

print(__doc__)
import os
import tempfile

from skopt import OptimizerSession, load_session
from skopt.benchmarks import branin


def evaluate(candidate):
    """Pretend to be a remote worker: evaluate the objective."""
    return branin(candidate.x)


# A state file makes every change durable and shareable across
# processes / machines (e.g. on a network filesystem).
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "session.pkl")
    session = OptimizerSession(
        dimensions=[(-5.0, 10.0), (0.0, 15.0)],
        n_initial_points=5,
        random_state=1,
        path=path)

    # Claim a first batch of candidates and hand them to workers.
    in_flight = session.claim(n_points=4)

    # Workers return out of order: candidate 1 finishes before 0.
    y1 = evaluate(in_flight[1])
    session.submit(in_flight[1].id, y1)
    y0 = evaluate(in_flight[0])
    session.submit(in_flight[0].id, y0)

    # Candidate 2 fails and candidate 3 is cancelled. Both remain
    # auditable but never enter the optimizer's history.
    session.fail(in_flight[2].id, error="worker lost connection")
    session.cancel(in_flight[3].id)

    # A second claim, processed in a fresh process via load_session(),
    # continues scheduling with the exact persisted state.
    resumed = load_session(path)
    more = resumed.claim(n_points=3)
    for candidate in more:
        resumed.submit(candidate.id, evaluate(candidate))

    result = resumed.get_result()
    print("completed evaluations:", len(result.x_iters))
    print("best value:", result.fun)
    print("best point:", result.x)

    audit = resumed.to_audit_dict()
    print("candidate states:",
          {c["id"]: c["state"] for c in audit["candidates"]})

    # Repeating a submission is rejected: each candidate contributes once.
    # >>> resumed.submit(more[0].id, 0.0)
    # SessionStateError: Candidate ... is already in terminal state
    # 'completed'; its result can only be submitted once.
