"""Tests for resumable optimization sessions.

The resume machinery is built on top of the ask/tell Optimizer and has to
guarantee that

* candidates keep a stable identity and a pending/completed/failed
  lifecycle,
* results arriving out of order are attributed to the right candidate and
  completed results can never be counted twice,
* an interrupted session continues from its last completed point, using the
  original random progress, without re-evaluating finished points and
  without treating outstanding candidates as failures,
* a corrupt checkpoint can never replace the last valid state,
* the plain ask/tell/refit path and runs without checkpoints keep behaving
  exactly as before.
"""
import copy
import pickle

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from skopt import Optimizer
from skopt.benchmarks import bench1
from skopt.optimizer import Candidate
from skopt.optimizer import CandidateStatus
from skopt.optimizer.optimizer import _points_equal as _same_point


def make_optimizer(n_initial_points=3, random_state=7):
    # A small skopt surrogate with sampling acquisition so the tests
    # exercise the model-based branch as well (the skopt wrapper implements
    # the `return_std` contract used by the acquisition functions).
    from skopt.learning import ExtraTreesRegressor
    base_estimator = ExtraTreesRegressor(n_estimators=5, random_state=2)
    return Optimizer(
        [(-2.0, 2.0)], base_estimator, n_initial_points=n_initial_points,
        acq_optimizer="sampling", random_state=random_state)


def make_dummy_optimizer(n_initial_points=3, random_state=7):
    # Random-search only: no surrogate model is ever fitted.
    return Optimizer(
        [(-2.0, 2.0)], base_estimator=None,
        n_initial_points=n_initial_points, random_state=random_state)


# ---------------------------------------------------------------------------
# Candidate identity and lifecycle
# ---------------------------------------------------------------------------

@pytest.mark.fast_test
def test_ask_registers_candidates_with_stable_ids():
    opt = make_dummy_optimizer()
    # several outstanding candidates are claimed in a single batch ...
    batch = opt.ask_candidate(n_points=2)
    assert isinstance(batch[0], Candidate)
    assert [c.id for c in batch] == [0, 1]
    assert all(c.is_pending for c in batch)
    assert [c.id for c in opt.pending_candidates] == [0, 1]
    assert opt.completed_candidates == [] and opt.failed_candidates == []

    # ... while asking again with one open candidate reuses its identity
    c0 = batch[0]
    assert opt.ask_candidate().id == c0.id

    # plain ask() registers candidates too; every drawn point gets an id
    x = opt.ask()
    assert any(_same_point(c.x, x) and c.is_pending for c in opt.candidates_)
    ids_before = [c.id for c in opt.candidates_]
    opt.ask()
    # the new draw gets its own candidate; existing ids are untouched
    assert [c.id for c in opt.candidates_[:len(ids_before)]] == ids_before


@pytest.mark.fast_test
def test_tell_candidate_closes_candidate_and_records_value():
    opt = make_dummy_optimizer()
    candidate = opt.ask_candidate()
    result = opt.tell_candidate(candidate, 1.5)
    assert candidate.is_completed and candidate.y == 1.5
    assert len(opt.completed_candidates) == 1
    assert opt.pending_candidates == []
    assert opt.Xi == [candidate.x] and opt.yi == [1.5]
    # tell_candidate returns the standard result object
    assert result.x_iters == opt.Xi


@pytest.mark.fast_test
def test_completed_candidate_cannot_be_reported_twice():
    opt = make_dummy_optimizer()
    candidate = opt.ask_candidate()
    opt.tell_candidate(candidate, 1.5)
    with pytest.raises(ValueError):
        opt.tell_candidate(candidate, 2.5)
    # the second value was not incorporated
    assert opt.yi == [1.5]
    with pytest.raises(ValueError):
        opt.tell_candidate(candidate.id, 2.5)


@pytest.mark.fast_test
def test_unknown_candidate_id_raises():
    opt = make_dummy_optimizer()
    with pytest.raises(ValueError):
        opt.tell_candidate(99, 1.0)
    with pytest.raises(ValueError):
        opt.fail_candidate(99)


@pytest.mark.fast_test
def test_fail_and_cancel_keep_best_value_and_history():
    opt = make_dummy_optimizer(n_initial_points=5)

    done = opt.ask_candidate()
    opt.tell_candidate(done, 0.5)
    best_after_one = opt.get_result().fun

    cancelled = opt.ask_candidate()
    # both names refer to the same underlying operation
    assert opt.cancel_candidate.__func__ is opt.fail_candidate.__func__
    opt.cancel_candidate(cancelled)

    assert cancelled.is_failed and cancelled.y is None
    assert [c.status for c in opt.candidates_] == [
        CandidateStatus.COMPLETED, CandidateStatus.FAILED]
    # the failed point never reached the surrogate history
    assert opt.Xi == [done.x]
    assert opt.get_result().fun == best_after_one
    # the initial-point budget is unchanged by the failure
    assert opt._n_initial_points == 4

    # failing twice is idempotent, completing a failed candidate is refused
    opt.fail_candidate(cancelled)
    with pytest.raises(ValueError):
        opt.tell_candidate(cancelled, 9.0)
    # completing first and then failing is also refused
    other = opt.ask_candidate()
    opt.tell_candidate(other, 0.2)
    with pytest.raises(ValueError):
        opt.fail_candidate(other)


# ---------------------------------------------------------------------------
# Out-of-order results across workers
# ---------------------------------------------------------------------------

@pytest.mark.fast_test
def test_out_of_order_results_keep_candidate_identity_and_order():
    opt = make_optimizer(n_initial_points=4)
    claimed = opt.ask_candidate(n_points=4)
    points = [c.x for c in claimed]
    assert [c.id for c in claimed] == [0, 1, 2, 3]

    # workers return results in reverse claim order
    for candidate in reversed(claimed):
        opt.tell_candidate(candidate, bench1(candidate.x))

    assert all(c.is_completed for c in claimed)
    # tell order in the numeric history follows result-arrival order ...
    assert opt.Xi == [c.x for c in reversed(claimed)]
    # ... while candidate history preserves claim/identity order
    assert [c.x for c in opt.candidates_] == points
    assert [c.y for c in opt.candidates_] == [bench1(x) for x in points]
    # ids remain unique and contiguous
    assert [c.id for c in opt.candidates_] == [0, 1, 2, 3]


@pytest.mark.fast_test
def test_batch_ask_tracks_all_candidates():
    opt = make_optimizer(n_initial_points=6)
    xs = opt.ask(n_points=4, strategy="cl_min")
    assert len(xs) == 4
    assert len(opt.pending_candidates) == 4
    # cache returns same points and does not create duplicates
    assert opt.ask(n_points=4, strategy="cl_min") == xs
    assert len(opt.candidates_) == 4

    opt.tell(xs, [bench1(x) for x in xs])
    assert len(opt.completed_candidates) == 4
    assert opt.pending_candidates == []


# ---------------------------------------------------------------------------
# Checkpoint / resume
# ---------------------------------------------------------------------------

def _rng_state(opt):
    return opt.rng.get_state()[1].copy()


def _assert_same_session(a, b):
    assert_array_equal(a.Xi, b.Xi)
    assert_array_equal(a.yi, b.yi)
    assert a._n_initial_points == b._n_initial_points
    assert_array_equal(_rng_state(a), _rng_state(b))
    assert a._next_candidate_id == b._next_candidate_id
    assert len(a.candidates_) == len(b.candidates_)
    for ca, cb in zip(a.candidates_, b.candidates_):
        assert ca.id == cb.id and ca.status == cb.status
        assert_array_equal(ca.x, cb.x)
        assert ca.y == cb.y


@pytest.mark.fast_test
def test_state_dict_round_trip_restores_full_state(tmp_path):
    opt = make_optimizer(n_initial_points=4)
    c0 = opt.ask_candidate()
    opt.tell_candidate(c0, bench1(c0.x))
    c1 = opt.ask_candidate()          # still pending at checkpoint time

    state = opt.state_dict()
    restored = Optimizer.from_state_dict(state)
    _assert_same_session(opt, restored)

    # pending work is still pending: not failed, not dropped, not re-created
    pending = restored.pending_candidates
    assert len(pending) == 1 and pending[0].id == c1.id
    assert pending[0].x == c1.x
    assert restored.failed_candidates == []
    assert len(restored.completed_candidates) == 1


@pytest.mark.fast_test
def test_pickle_from_older_session_initializes_registry():
    # Sessions pickled before the candidate registry existed must keep
    # working: the registry is initialized lazily on unpickling.
    opt = make_dummy_optimizer(n_initial_points=3)
    x = opt.ask()
    opt.tell(x, bench1(x))
    legacy_state = copy.deepcopy(opt.__dict__)
    for key in ("candidates_", "_next_candidate_id", "_pending",
                "_candidate_index"):
        legacy_state.pop(key, None)

    restored = Optimizer.__new__(Optimizer)
    restored.__setstate__(legacy_state)
    assert restored.candidates_ == []
    c = restored.ask_candidate()
    assert c.is_pending and c.id == 0
    restored.tell_candidate(c, 0.5)
    assert len(restored.Xi) == 2


@pytest.mark.fast_test
def test_dump_and_load_via_file(tmp_path):
    opt = make_optimizer(n_initial_points=3)
    for _ in range(3):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
    outstanding = opt.ask_candidate()

    path = tmp_path / "session.pkl"
    opt.dump(path)
    # explicit alias behaves identically
    opt.dump_checkpoint(tmp_path / "alias.pkl")

    loaded = Optimizer.load(path)
    loaded_alias = Optimizer.load_checkpoint(tmp_path / "alias.pkl")
    _assert_same_session(opt, loaded)
    _assert_same_session(opt, loaded_alias)

    # the pending candidate is handed out again with its original identity
    resumed_candidate = loaded.ask_candidate()
    assert resumed_candidate.id == outstanding.id
    assert resumed_candidate.x == outstanding.x


@pytest.mark.fast_test
def test_dump_keeps_compression_suffix(tmp_path):
    # joblib chooses the compressor from the extension; the atomic staging
    # file must preserve it so `.gz` checkpoints stay compressed and readable.
    opt = make_optimizer(n_initial_points=2)
    c = opt.ask_candidate()
    opt.tell_candidate(c, bench1(c.x))
    path = tmp_path / "session.pkl.gz"
    opt.dump(path)
    assert path.read_bytes()[:2] == b"\x1f\x8b"  # gzip magic
    _assert_same_session(opt, Optimizer.load(path))


@pytest.mark.fast_test
def test_pickle_round_trip(tmp_path):
    opt = make_optimizer(n_initial_points=2)
    c = opt.ask_candidate()
    opt.tell_candidate(c, 1.0)
    opt.ask_candidate()
    path = tmp_path / "plain.pkl"
    with open(path, "wb") as fh:
        pickle.dump(opt, fh)
    with open(path, "rb") as fh:
        loaded = pickle.load(fh)
    _assert_same_session(opt, loaded)


@pytest.mark.fast_test
def test_state_dict_is_detached_from_running_session(tmp_path):
    # Taking a snapshot must not need a process pause: continuing to use the
    # optimizer afterwards must leave the snapshot untouched.
    opt = make_optimizer(n_initial_points=4)
    c0 = opt.ask_candidate()
    opt.tell_candidate(c0, bench1(c0.x))
    pending = opt.ask_candidate()
    state = opt.state_dict()

    # keep using the live optimizer after the snapshot was taken
    opt.tell_candidate(pending, bench1(pending.x))
    for _ in range(2):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
    opt.ask_candidate()

    restored = Optimizer.from_state_dict(state)
    assert [c.id for c in restored.pending_candidates] == [pending.id]
    assert len(restored.Xi) == 1

    # the restored random generator is a private copy, not the live one
    assert restored.rng is not opt.rng
    assert not np.array_equal(_rng_state(restored), _rng_state(opt))


@pytest.mark.fast_test
def test_repeated_restore_gives_identical_session(tmp_path):
    opt = make_optimizer(n_initial_points=4)
    for _ in range(2):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
    opt.ask_candidate()
    path = tmp_path / "session.pkl"
    opt.dump(path)

    first = Optimizer.load(path)
    second = Optimizer.load(path)
    _assert_same_session(first, second)
    assert first.ask_candidate().id == second.ask_candidate().id


@pytest.mark.fast_test
def test_repeated_restore_does_not_advance_random_progress(tmp_path):
    # Restoring the same checkpoint twice and consuming the pending work from
    # each copy must not consume random numbers, i.e. the rng state after the
    # restore is exactly the persisted one.
    opt = make_optimizer(n_initial_points=3)
    for _ in range(3):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
    opt.ask_candidate()
    persisted_state = opt.rng.get_state()[1].copy()
    path = tmp_path / "session.pkl"
    opt.dump(path)

    for _ in range(2):
        restored = Optimizer.load(path)
        assert_array_equal(_rng_state(restored), persisted_state)
        restored.ask_candidate()  # serves the pending candidate
        assert_array_equal(_rng_state(restored), persisted_state)


@pytest.mark.fast_test
def test_resume_does_not_re_evaluate_completed_points(tmp_path):
    opt = make_optimizer(n_initial_points=5)
    completed = []
    for _ in range(3):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
        completed.append(c.x)
    pending = opt.ask_candidate()
    opt.dump(tmp_path / "session.pkl")

    loaded = Optimizer.load(tmp_path / "session.pkl")
    # first suggestion is the outstanding candidate, not a fresh point
    again = loaded.ask_candidate()
    assert again.id == pending.id and again.x == pending.x
    loaded.tell_candidate(again, bench1(again.x))

    # every completed point occurs exactly once in the history
    for x in completed:
        assert sum(int(np.array_equal(x, xi)) for xi in loaded.Xi) == 1
    assert len(loaded.yi) == 4


@pytest.mark.fast_test
def test_resume_continues_with_original_random_progress(tmp_path):
    # An uninterrupted run and an interrupted/resumed run must produce the
    # same candidate history and numeric trajectory.
    def run(opt, steps):
        seen = []
        for _ in range(steps):
            c = opt.ask_candidate()
            y = bench1(c.x)
            opt.tell_candidate(c, y)
            seen.append((c.id, list(c.x), y))
        return seen

    uninterrupted = make_optimizer()
    full_trace = run(uninterrupted, 6)

    interrupted = make_optimizer()
    first_trace = run(interrupted, 3)
    interrupted.dump(tmp_path / "session.pkl")
    resumed = Optimizer.load(tmp_path / "session.pkl")
    rest_trace = run(resumed, 3)

    assert first_trace + rest_trace == full_trace
    assert_array_equal(resumed.Xi, uninterrupted.Xi)
    assert_array_equal(resumed.yi, uninterrupted.yi)
    assert_array_equal(_rng_state(resumed), _rng_state(uninterrupted))


@pytest.mark.fast_test
def test_resume_after_interruption_between_ask_and_tell(tmp_path):
    # Interrupt exactly after ask: the point is pending and must survive.
    opt = make_optimizer(n_initial_points=3)
    c_done = opt.ask_candidate()
    opt.tell_candidate(c_done, 0.9)
    c_open = opt.ask_candidate()
    opt.dump(tmp_path / "session.pkl")

    resumed = Optimizer.load(tmp_path / "session.pkl")
    assert len(resumed.pending_candidates) == 1
    # the same open candidate, with the same identity, is handed out again
    assert resumed.ask_candidate().id == c_open.id
    # completing it later is accepted and counted once
    resumed.tell_candidate(resumed.ask_candidate(), 0.1)
    assert resumed.yi == [0.9, 0.1]
    assert len(resumed.completed_candidates) == 2


@pytest.mark.fast_test
def test_cancel_pending_candidate_after_resume(tmp_path):
    opt = make_optimizer(n_initial_points=4)
    c0 = opt.ask_candidate()
    opt.tell_candidate(c0, 1.0)
    cancelled = opt.ask_candidate()
    opt.dump(tmp_path / "session.pkl")

    resumed = Optimizer.load(tmp_path / "session.pkl")
    resumed.fail_candidate(cancelled.id)
    assert resumed.failed_candidates[0].id == cancelled.id
    # best value untouched and no extra observation
    assert resumed.get_result().fun == 1.0
    assert resumed.Xi == [c0.x]

    # after cancelling, new suggestions continue from the restored rng
    fresh = resumed.ask_candidate()
    assert fresh.is_pending and fresh.id == cancelled.id + 1


@pytest.mark.fast_test
def test_resume_with_batch_pending_reuses_outstanding_work(tmp_path):
    opt = make_optimizer(n_initial_points=8)
    batch = opt.ask_candidate(n_points=4)
    # half of the batch completes, then the process dies
    opt.tell_candidate(batch[0], bench1(batch[0].x))
    opt.tell_candidate(batch[3], bench1(batch[3].x))
    opt.dump(tmp_path / "session.pkl")

    resumed = Optimizer.load(tmp_path / "session.pkl")
    assert {c.id for c in resumed.pending_candidates} == {
        batch[1].id, batch[2].id}

    # asking for four candidates reuses the two pending ones first and only
    # generates two fresh points
    candidates = resumed.ask_candidate(n_points=4)
    assert [c.id for c in candidates[:2]] == [batch[1].id, batch[2].id]
    assert all(c.is_pending for c in candidates[:2])
    assert candidates[2].id not in {c.id for c in batch}
    assert len(candidates) == 4


@pytest.mark.fast_test
def test_resume_transfers_session_between_processes(tmp_path):
    # Simulate handing the session to another process: only the file is
    # shared, never any in-memory object.
    opt = make_optimizer(n_initial_points=5)
    for _ in range(4):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
    outstanding = opt.ask_candidate()
    expected_rng = _rng_state(opt)
    path = tmp_path / "session.pkl"
    opt.dump(path)

    state = Optimizer.load(path).state_dict()
    other_process = Optimizer.from_state_dict(pickle.loads(
        pickle.dumps(state)))
    assert_array_equal(_rng_state(other_process), expected_rng)
    assert other_process.pending_candidates[0].id == outstanding.id
    assert_array_equal(other_process.Xi, opt.Xi)
    assert_array_equal(other_process.yi, opt.yi)


# ---------------------------------------------------------------------------
# Corrupt checkpoints never replace the last valid state
# ---------------------------------------------------------------------------

@pytest.mark.fast_test
def test_corrupt_checkpoint_does_not_destroy_previous_state(tmp_path):
    opt = make_optimizer(n_initial_points=4)
    for _ in range(3):
        c = opt.ask_candidate()
        opt.tell_candidate(c, bench1(c.x))
    path = tmp_path / "session.pkl"
    opt.dump(path)
    valid_bytes = path.read_bytes()

    # A failed serialization (e.g. an unpicklable value) must leave the old
    # checkpoint untouched and not leave staging files behind.
    bad_opt = make_optimizer(n_initial_points=2)
    bad_opt.specs["args"]["unpicklable"] = lambda x: x  # not picklable
    with pytest.raises(Exception):
        bad_opt.dump(path)

    assert path.read_bytes() == valid_bytes
    assert not [p for p in tmp_path.iterdir() if p.name != path.name]
    _assert_same_session(opt, Optimizer.load(path))


@pytest.mark.fast_test
def test_truncated_checkpoint_file_is_rejected(tmp_path):
    opt = make_optimizer(n_initial_points=3)
    c = opt.ask_candidate()
    opt.tell_candidate(c, bench1(c.x))
    path = tmp_path / "session.pkl"
    opt.dump(path)

    truncated = tmp_path / "truncated.pkl"
    truncated.write_bytes(path.read_bytes()[:64])
    with pytest.raises(Exception):
        Optimizer.load(truncated)
    # the valid checkpoint is still readable
    _assert_same_session(opt, Optimizer.load(path))


@pytest.mark.fast_test
def test_checkpoint_version_is_validated():
    with pytest.raises(ValueError):
        Optimizer.from_state_dict({"not": "a checkpoint"})
    future = make_optimizer().state_dict()
    future["checkpoint_version"] = 10 ** 6
    with pytest.raises(ValueError):
        Optimizer.from_state_dict(future)


# ---------------------------------------------------------------------------
# Backwards compatibility: plain ask/tell, refit and no-checkpoint runs
# ---------------------------------------------------------------------------

@pytest.mark.fast_test
def test_plain_ask_tell_serial_loop_unchanged():
    opt = make_optimizer(n_initial_points=3)
    opt.run(bench1, n_iter=5)
    assert len(opt.Xi) == 5
    # every plain-tell point is reconciled with a registered candidate
    assert len(opt.completed_candidates) == 5
    assert all(c.is_completed for c in opt.candidates_)


@pytest.mark.fast_test
def test_plain_ask_batch_results_unchanged():
    # The historic batch ask must keep producing the same points and leave
    # the random state on the same trajectory as before candidate tracking.
    def draw(seed):
        opt = make_dummy_optimizer(n_initial_points=10, random_state=seed)
        xs = opt.ask(n_points=3)
        state = _rng_state(opt)
        return xs, state

    xs, state = draw(11)
    # asking for the same batch again is served from the cache
    opt = make_dummy_optimizer(n_initial_points=10, random_state=11)
    assert opt.ask(n_points=3) == xs
    assert_array_equal(_rng_state(opt), state)
    # a plain single ask returns a point list of the right shape
    single = opt.ask()
    assert len(single) == 1


@pytest.mark.fast_test
def test_tell_with_fit_false_still_works():
    opt = make_optimizer(n_initial_points=3)
    for _ in range(2):
        x = opt.ask()
        opt.tell(x, bench1(x), fit=False)
    assert len(opt.models) == 0
    x = opt.ask()
    result = opt.tell(x, bench1(x))  # triggers the first fit
    assert len(result.models) >= 1


@pytest.mark.fast_test
def test_external_points_have_no_candidate_but_remain_supported():
    # Users may tell points that never came from ask(); this legacy path
    # must keep working without creating or requiring candidates.
    opt = make_dummy_optimizer(n_initial_points=3)
    opt.tell([0.5], 2.0)
    assert opt.Xi == [[0.5]] and opt.yi == [2.0]
    assert opt.completed_candidates == []
    # subsequent ask/tell still functions
    c = opt.ask_candidate()
    assert c.is_pending


@pytest.mark.fast_test
def test_checkpoint_free_run_unaffected_by_failed_other_session(tmp_path):
    # An exception in one session's history must not leak into another one.
    good = make_dummy_optimizer(random_state=1)
    noisy = make_dummy_optimizer(random_state=2)
    c = noisy.ask_candidate()
    noisy.fail_candidate(c)
    noisy.dump(tmp_path / "noisy.pkl")

    g0 = good.ask_candidate()
    good.tell_candidate(g0, bench1(g0.x))
    assert good.failed_candidates == []
    assert good._next_candidate_id == 1


@pytest.mark.fast_test
def test_resume_during_initial_random_phase(tmp_path):
    # A checkpoint taken before the first surrogate fit must not materialize
    # the model-only next_xs_/_next_x attributes: the resumed optimizer has
    # to cross the initial-points boundary and fit its first model cleanly.
    opt = make_optimizer(n_initial_points=3)
    first = opt.ask_candidate()
    opt.tell_candidate(first, bench1(first.x))
    opt.ask_candidate()  # still pending, _n_initial_points > 0
    assert not hasattr(opt, "next_xs_")
    opt.dump(tmp_path / "early.pkl")

    resumed = Optimizer.load(tmp_path / "early.pkl")
    assert not hasattr(resumed, "next_xs_")
    for _ in range(4):
        candidate = resumed.ask_candidate()
        resumed.tell_candidate(candidate, bench1(candidate.x))
    assert len(resumed.models) >= 1


@pytest.mark.fast_test
def test_per_second_acquisition_resume(tmp_path):
    from skopt.learning import ExtraTreesRegressor
    opt = Optimizer(
        [(-2.0, 2.0)], ExtraTreesRegressor(n_estimators=5, random_state=2),
        acq_func="EIps", acq_optimizer="sampling",
        n_initial_points=2, random_state=3)
    c = opt.ask_candidate()
    opt.tell_candidate(c, (bench1(c.x), 1.0))
    assert c.is_completed
    opt.dump(tmp_path / "ps.pkl")
    resumed = Optimizer.load(tmp_path / "ps.pkl")
    c2 = resumed.ask_candidate()
    resumed.tell_candidate(c2, (bench1(c2.x), 2.0))
    assert len(resumed.yi) == 2
    # log-time trajectory is present in the result object
    result = resumed.get_result()
    assert len(result.log_time) == 2


@pytest.mark.fast_test
def test_copy_is_independent_of_candidate_registry():
    opt = make_optimizer(n_initial_points=4)
    c = opt.ask_candidate()
    opt.tell_candidate(c, bench1(c.x))
    clone_opt = opt.copy()
    assert clone_opt.candidates_ == []
    assert clone_opt._next_candidate_id == 0
    # the parent registry is untouched by the copy
    assert len(opt.candidates_) == 1
