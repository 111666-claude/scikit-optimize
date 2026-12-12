"""Tests for identity-aware, persistent :class:`OptimizerSession`.

These tests cover the behaviour required when several worker processes
claim candidates in parallel and submit their results out of order:

* candidates keep stable identities and each contributes at most once,
* failed/cancelled candidates stay auditable but never enter the
  optimizer's completed history,
* out-of-order submissions reproduce the single-process numerical
  trajectory because results are applied in claim-id order,
* persisted sessions can be resumed and concurrent processes cannot
  clobber each other's state,
* the plain ``ask``/``tell`` passthrough keeps Optimizer semantics.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.testing import assert_equal

from skopt import CANCELLED
from skopt import COMPLETED
from skopt import FAILED
from skopt import load_session
from skopt import Optimizer
from skopt import OptimizerSession
from skopt import PENDING
from skopt import SessionStateError
from skopt import UnknownCandidateError
from skopt.learning import GaussianProcessRegressor as SKGP


SPACE = [(-2.0, 2.0)]
N_INITIAL = 4


def _gp(seed=0):
    # Constructed directly so the test does not depend on estimator
    # string cooking, whose n_jobs path is not compatible with newer
    # sklearn releases.
    return SKGP(kernel=None, normalize_y=True, noise="gaussian",
                n_restarts_optimizer=2, random_state=seed)


def make_session(path=None, seed=0, **kwargs):
    kwargs.setdefault("n_initial_points", N_INITIAL)
    return OptimizerSession(SPACE, _gp(seed), random_state=seed,
                            path=path, **kwargs)


def make_optimizer(seed=0, **kwargs):
    kwargs.setdefault("n_initial_points", N_INITIAL)
    return Optimizer(SPACE, _gp(seed), random_state=seed, **kwargs)


def objective(x):
    return float(x[0]) ** 2


@pytest.mark.fast_test
def test_claim_assigns_stable_identities():
    session = make_session()
    first = session.claim()
    assert isinstance(first.id, int)
    assert_equal(first.id, 0)
    assert_equal(first.state, PENDING)

    second = session.claim()
    assert_equal(second.id, 1)

    batch = session.claim(n_points=3)
    assert_equal([c.id for c in batch], [2, 3, 4])
    assert all(c.state == PENDING for c in batch)
    # ids are unique even across single and batch claims
    assert_equal(len({c.id for c in session.candidates}), 5)


@pytest.mark.fast_test
def test_submit_applies_results_in_claim_order():
    session = make_session()
    claims = session.claim(n_points=4)
    values = [objective(c.x) for c in claims]

    # Submit the second candidate first: nothing can be applied yet,
    # because the first candidate is still pending.
    assert session.submit(claims[1].id, values[1]) is None
    assert not session.get_candidate(claims[1].id).applied
    assert_equal(len(session.optimizer.Xi), 0)

    # Submitting the first drains both, in claim-id order.
    session.submit(claims[0].id, values[0])
    assert session.get_candidate(claims[0].id).applied
    assert session.get_candidate(claims[1].id).applied
    assert_array_equal(session.optimizer.yi, values[:2])
    assert_array_equal(session.optimizer.Xi,
                       [claims[0].x, claims[1].x])


@pytest.mark.fast_test
def test_each_candidate_contributes_only_once():
    session = make_session()
    candidate = session.claim()
    session.submit(candidate.id, 1.0)

    with pytest.raises(SessionStateError):
        session.submit(candidate.id, 2.0)
    # the stored value and history are untouched
    assert_equal(session.get_candidate(candidate.id).y, 1.0)
    assert_array_equal(session.optimizer.yi, [1.0])

    with pytest.raises(UnknownCandidateError):
        session.submit(123, 1.0)


@pytest.mark.fast_test
def test_failed_and_cancelled_are_auditable_but_not_applied():
    session = make_session()
    claims = session.claim(n_points=5)

    session.fail(claims[1].id, error="worker died")
    session.cancel(claims[2].id)

    assert_equal(session.get_candidate(claims[1].id).state, FAILED)
    assert_equal(session.get_candidate(claims[2].id).state, CANCELLED)
    assert_equal([c.id for c in session.failed_candidates],
                 [claims[1].id])
    assert_equal([c.id for c in session.cancelled_candidates],
                 [claims[2].id])

    # terminal candidates reject every further transition
    for method, args in ((session.submit, (claims[1].id, 1.0)),
                         (session.fail, (claims[1].id,)),
                         (session.cancel, (claims[2].id,))):
        with pytest.raises(SessionStateError):
            method(*args)

    # complete the remaining candidates; the failed and cancelled ones
    # are skipped and never reach the optimizer history
    session.submit(claims[0].id, objective(claims[0].x))
    session.submit(claims[3].id, objective(claims[3].x))
    session.submit(claims[4].id, objective(claims[4].x))

    assert_equal([c.id for c in session.completed_candidates],
                 [claims[0].id, claims[3].id, claims[4].id])
    assert_equal(len(session.optimizer.Xi), 3)
    result = session.get_result()
    assert_equal(len(result.x_iters), 3)

    audit = session.to_audit_dict()
    states = {c["id"]: c["state"] for c in audit["candidates"]}
    assert_equal(states[claims[1].id], FAILED)
    assert_equal(states[claims[2].id], CANCELLED)


@pytest.mark.fast_test
def test_arrival_order_does_not_change_numerical_trajectory():
    # Same claims and outcomes, two different arrival permutations:
    # the optimizer state must be identical after resuming from disk.
    def run(permutation, path):
        if os.path.exists(path):
            os.unlink(path)
        session = make_session(path)
        claims = session.claim(n_points=6)
        values = [objective(c.x) for c in claims]
        session.cancel(claims[5].id)
        for index in permutation:
            if index == 5:
                continue
            if index == 3:
                session.fail(claims[3].id, error="boom")
            else:
                session.submit(claims[index].id, values[index])
        return load_session(path), values

    with tempfile.TemporaryDirectory() as tmp:
        forward, values = run(
            [0, 1, 2, 3, 4, 5], os.path.join(tmp, "forward.pkl"))
        reversed_, _ = run(
            [4, 2, 1, 0, 3, 5], os.path.join(tmp, "reversed.pkl"))

    assert_array_equal(forward.optimizer.Xi, reversed_.optimizer.Xi)
    assert_array_equal(forward.optimizer.yi, reversed_.optimizer.yi)
    assert_equal(len(forward.optimizer.models),
                 len(reversed_.optimizer.models))
    assert_equal(forward.get_result().fun, reversed_.get_result().fun)
    # failed and cancelled are present in the ledger but not in history
    assert_equal(len(forward.optimizer.Xi), 4)


@pytest.mark.fast_test
def test_session_matches_single_process_optimizer():
    optimizer = make_optimizer(seed=7)
    session = make_session(seed=7)

    for _ in range(7):
        x = optimizer.ask()
        optimizer.tell(x, objective(x))

        candidate = session.claim()
        session.submit(candidate.id, objective(candidate.x))

    # identical candidate points, observations and numerical trajectory
    assert_array_equal(optimizer.Xi, session.optimizer.Xi)
    assert_array_equal(optimizer.yi, session.optimizer.yi)
    assert np.allclose(optimizer.get_result().fun,
                       session.get_result().fun)


@pytest.mark.fast_test
def test_persisted_state_survives_resume_and_keeps_scheduling():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "session.pkl")
        session = make_session(path)
        claims = session.claim(n_points=N_INITIAL)
        for candidate in claims:
            session.submit(candidate.id, objective(candidate.x))
        yi_before = list(session.optimizer.yi)

        resumed = load_session(path)
        assert_array_equal(resumed.optimizer.yi, yi_before)
        assert_equal([c.id for c in resumed.candidates],
                     [c.id for c in claims])

        # scheduling continues with fresh ids after resume
        candidate = resumed.claim()
        assert_equal(candidate.id, N_INITIAL)
        resumed.submit(candidate.id, 0.123)

        again = load_session(path)
        assert_array_equal(again.optimizer.yi[-1], 0.123)
        assert again.get_candidate(candidate.id).applied


@pytest.mark.fast_test
def test_existing_state_file_is_not_overwritten():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "session.pkl")
        session = make_session(path)
        session.claim()
        with pytest.raises(FileExistsError):
            make_session(path)
        with pytest.raises(FileNotFoundError):
            load_session(os.path.join(tmp, "missing.pkl"))


@pytest.mark.fast_test
def test_ask_tell_passthrough_matches_optimizer():
    # sobol makes repeated ask() return the same point, which lets us
    # compare the passthrough against a bare optimizer directly
    session = make_session(seed=3, initial_point_generator="sobol")
    optimizer = make_optimizer(seed=3, initial_point_generator="sobol")

    x_session = session.ask()
    x_optimizer = optimizer.ask()
    assert_equal(x_session, x_optimizer)
    assert_equal(session.ask(), session.ask())

    result = session.tell(x_session, 0.42)
    raw_result = optimizer.tell(x_optimizer, 0.42)
    assert_array_equal(session.optimizer.yi, [0.42])
    assert_equal(result.fun, raw_result.fun)


@pytest.mark.fast_test
def test_invalid_submission_is_rejected_before_drain():
    session = make_session()
    candidate = session.claim()
    with pytest.raises((ValueError, TypeError)):
        session.submit(candidate.id, "not-a-number")
    # the rejected submission leaves no trace in ledger or history
    assert_equal(session.get_candidate(candidate.id).state, PENDING)
    assert_equal(session.optimizer.Xi, [])


@pytest.mark.fast_test
def test_failing_low_id_candidate_unblocks_later_results():
    session = make_session()
    claims = session.claim(n_points=3)
    # later candidates complete while candidate 0 is still pending
    session.submit(claims[1].id, 1.0)
    session.submit(claims[2].id, 2.0)
    assert_equal(session.optimizer.Xi, [])

    # failing candidate 0 must not enter history but must release the
    # completed candidates blocked behind it, in claim order
    session.fail(claims[0].id, error="lost worker")
    assert_array_equal(session.optimizer.yi, [1.0, 2.0])
    assert_equal([c.id for c in session.completed_candidates],
                 [claims[1].id, claims[2].id])
    assert_equal(session.failed_candidates[0].id, claims[0].id)


@pytest.mark.fast_test
def test_independent_sessions_are_isolated():
    with tempfile.TemporaryDirectory() as tmp:
        path_a = os.path.join(tmp, "task_a.pkl")
        path_b = os.path.join(tmp, "task_b.pkl")
        task_a = make_session(path_a, seed=1)
        task_b = make_session(path_b, seed=2)

        claims_a = task_a.claim(n_points=N_INITIAL)
        for candidate in claims_a:
            task_a.submit(candidate.id, objective(candidate.x))
        # an exception in task A cannot affect task B: separate files,
        # separate id sequences and separate histories
        task_a.fail(task_a.claim().id, error="fatal")

        claim_b = task_b.claim()
        assert_equal(claim_b.id, 0)
        assert_equal(task_b.optimizer.Xi, [])

        resumed_a = load_session(path_a)
        resumed_b = load_session(path_b)
        assert_equal(len(resumed_a.optimizer.Xi), N_INITIAL)
        assert_equal(resumed_b.candidates[0].id, 0)
        assert_equal(resumed_b.pending_candidates[0].id, 0)
        # the failed candidate is auditable only inside its own session
        assert_equal(len(resumed_a.failed_candidates), 1)
        assert_equal(resumed_b.failed_candidates, [])


def _worker_script():
    return (
        "import sys, time\n"
        "sys.path.insert(0, %r)\n"
        "import warnings; warnings.filterwarnings('ignore')\n"
        "from skopt import load_session, SessionStateError\n"
        "path, op, cid, value, delay = sys.argv[1:6]\n"
        "time.sleep(float(delay))\n"
        "session = load_session(path)\n"
        "cid = int(cid)\n"
        "try:\n"
        "    if op == 'submit':\n"
        "        session.submit(cid, float(value))\n"
        "    elif op == 'fail':\n"
        "        session.fail(cid, error='worker-error')\n"
        "    else:\n"
        "        session.cancel(cid)\n"
        "    print('OK')\n"
        "except SessionStateError:\n"
        "    sys.exit(2)\n"
        % os.path.abspath(os.path.join(os.path.dirname(__file__),
                                       "..", ".."))
    )


def test_concurrent_processes_share_one_consistent_session(tmp_path):
    path = str(tmp_path / "session.pkl")
    script = tmp_path / "worker.py"
    script.write_text(_worker_script())

    session = make_session(path, seed=11, n_initial_points=6)
    claims = session.claim(n_points=8)
    values = [objective(c.x) + 0.1 * i for i, c in enumerate(claims)]
    outcomes = {0: "submit", 1: "submit", 2: "fail", 3: "submit",
                4: "cancel", 5: "submit", 6: "submit", 7: "submit"}

    rng = np.random.RandomState(0)
    jobs = []
    for cid, op in outcomes.items():
        jobs.append((op, cid, values[cid], rng.rand() * 0.5))
    # late submissions that must be rejected by the state machine
    jobs.append(("submit", 4, values[4], 0.6))   # candidate 4 cancelled
    jobs.append(("submit", 0, values[0], 0.7))   # candidate 0 completed

    results = []
    for op, cid, value, delay in jobs:
        results.append(subprocess.run(
            [sys.executable, str(script), path, op, str(cid),
             str(value), str(delay)],
            capture_output=True, text=True))

    assert all(r.returncode in (0, 2) for r in results), \
        [r.stderr for r in results]
    assert_equal(sum(r.returncode == 2 for r in results), 2)

    final = load_session(path)
    states = {c.id: c.state for c in final.candidates}
    assert_equal(states, {0: COMPLETED, 1: COMPLETED, 2: FAILED,
                          3: COMPLETED, 4: CANCELLED, 5: COMPLETED,
                          6: COMPLETED, 7: COMPLETED})
    assert_equal([c.id for c in final.completed_candidates],
                 [0, 1, 3, 5, 6, 7])
    assert_equal(len(final.optimizer.Xi), 6)

    # a single-process replay of the same claims/outcomes must yield
    # exactly the same history and best value
    reference = make_session(seed=11, n_initial_points=6)
    ref_claims = reference.claim(n_points=8)
    assert_array_equal([c.x for c in ref_claims],
                       [c.x for c in claims])
    for candidate in ref_claims:
        op = outcomes[candidate.id]
        if op == "submit":
            reference.submit(candidate.id, values[candidate.id])
        elif op == "fail":
            reference.fail(candidate.id)
        else:
            reference.cancel(candidate.id)

    assert_array_equal(reference.optimizer.Xi, final.optimizer.Xi)
    assert_array_equal(reference.optimizer.yi, final.optimizer.yi)
    assert_equal(reference.get_result().fun, final.get_result().fun)
