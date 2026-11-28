"""Behavioural tests for the six fixed defects.

Each test drives the public entry points in ``game.tetris`` at a different
render rate / thread count and asserts that the *physics* outcome is the same.
"""

import threading

import pytest

import game.tetris as tetris


# ---------------------------------------------------------------------------
# 1. Lock delay is measured in physics time, not render frames.
# ---------------------------------------------------------------------------

def lock_start_delta_at(fps):
    state = tetris.create_state(seed=7, rules={
        "gravity_rows_per_sec": 3.0, "lock_delay": 0.5})
    dt = 1.0 / fps
    armed_at = None
    for _ in range(int(30 / dt)):
        tetris.step_tetris(state, dt=dt)
        if state["lock"]["active"] and armed_at is None:
            armed_at = state["time"]
        if state["stats"]["locks"]:
            return state["time"] - armed_at
    raise AssertionError("piece never locked")


@pytest.mark.parametrize("fps", [30, 60, 144, 240])
def test_lock_delay_is_physics_time(fps):
    # A 0.5 s window must take 0.5 s at every refresh rate.
    assert lock_start_delta_at(fps) == pytest.approx(0.5, abs=0.02)


def test_lock_reset_budget_then_forced_lock():
    state = tetris.create_state(seed=7, rules={
        "gravity_rows_per_sec": 60, "lock_delay": 0.5,
        "max_lock_resets": 2})
    while not state["lock"]["active"]:
        tetris.step_tetris(state, dt=0.002)
    for _ in range(5):
        tetris.tetris_lock_delay_reset(state=state, resets=1)
    # Budget exhausted: further resets are refused.
    before = state["lock"]["resets"]
    assert tetris.tetris_lock_delay_reset(state=state, resets=1)["resets"] == before


def test_next_piece_does_not_inherit_expired_lock():
    state = tetris.create_state(seed=7, rules={
        "gravity_rows_per_sec": 60, "lock_delay": 0.5})
    locks = []
    for _ in range(int(8.0 * 100)):
        tetris.step_tetris(state, dt=0.01)
        if state["stats"]["locks"] and (
                not locks or locks[-1] != state["stats"]["locks"]):
            locks.append(state["stats"]["locks"])
            active = state["lock"]["piece_id"]
            assert active in (None, state["piece"]["id"] if state["piece"] else active)
    assert len(locks) >= 1


# ---------------------------------------------------------------------------
# 2. 7-bag prefetch/commit is lock protected and seed-replayable.
# ---------------------------------------------------------------------------

def test_bag_is_seven_pieces_and_replayable():
    state = tetris.create_state(seed=42)
    first = tetris.tetris_bag_7_rng_commit(state=state)
    tetris.tetris_bag_7_rng_commit(state=state)
    for record in state["bag"]["history"]:
        assert sorted(record["values"]) == sorted(tetris.PIECES)
        assert record["values"] == tetris._bag_values(42, record["index"])
    assert first["values"] == tetris._bag_values(42, first["index"])


def test_same_seed_same_stream():
    a = tetris.determinism_tetris(seed=1234)["stream"]
    b = tetris.determinism_tetris(seed=1234)["stream"]
    c = tetris.determinism_tetris(seed=999)["stream"]
    assert a == b
    assert a != c


def test_concurrent_bag_commits_keep_fifo_order():
    state = tetris.create_state(seed=5)
    start = len(state["bag"]["history"])
    lock = threading.Lock()
    errors = []

    def worker():
        try:
            tetris.tetris_bag_7_rng_commit(state=state, lock=lock)
        except Exception as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    indices = [r["index"] for r in state["bag"]["history"]]
    assert indices == list(range(len(indices)))       # contiguous, no reuse
    assert len(indices) == start + 8                  # exactly one bag each
    assert len(state["bag"]["queue"]) >= 3


# ---------------------------------------------------------------------------
# 3. Line clears settle exactly once.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lines,score", [(1, 100), (2, 300), (3, 500), (4, 800)])
def test_four_line_clear_is_one_commit(lines, score):
    result = tetris.tetris_lineclear_defer(lines=lines, workers=4,
                                           rules={"level": 1})
    assert result["commits"] == 1
    assert result["delta_lines"] == lines
    assert result["score"] == score
    assert result["combo"] == 0  # exactly one combo increment


def test_concurrent_clear_commit_is_idempotent():
    state = tetris._lineclear_scenario(3, 4)
    lock = threading.Lock()

    def worker():
        tetris._commit_clear(state, lock=lock)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["stats"]["lines"] == 4
    assert state["stats"]["score"] == 800
    assert state["clear"]["commits"] == 1


def test_clear_commit_after_physics_delay():
    state = tetris._lineclear_scenario(3, 4)
    for _ in range(int(0.3 / 0.001)):
        tetris.step_tetris(state, dt=0.001)
    assert state["clear"]["commits"] == 1
    assert state["stats"]["lines"] == 4


# ---------------------------------------------------------------------------
# 4. DAS / ARR / soft drop use independent physics timers.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fps", [30, 60, 144, 240])
def test_das_arr_repeat_is_fps_independent(fps):
    result = tetris.tetris_das_arr_repeat(duration=0.5, das=0.167,
                                         arr=0.033, fps=fps)
    assert result["moves"] == 12
    assert result["fps_independent"] is True


def test_soft_drop_does_not_trigger_horizontal_moves():
    state = tetris.create_state(seed=5, rules={"soft_drop_interval": 0.02})
    for tick in range(60):
        events = [{"type": "soft_drop", "held": True}] if tick == 0 else []
        tetris.step_tetris(state, dt=1 / 60, events=events)
    assert state["input"]["soft_drop"]["moves"] > 0
    assert state["input"]["move"]["moves"] == 0


# ---------------------------------------------------------------------------
# 5. Pause snapshot preserves lock progress and gravity accumulator.
# ---------------------------------------------------------------------------

def test_pause_resume_keeps_gravity_and_lock():
    state = tetris.create_state(seed=9,
                                rules={"gravity_rows_per_sec": 0.5})
    for _ in range(30):
        tetris.step_tetris(state, dt=1 / 144)
    accumulator = state["piece"]["drop_accum"]
    snapshot = tetris.pause_tetris(state)
    resumed = tetris.resume_tetris(snapshot)
    assert resumed["paused"] is False
    assert resumed["time"] == pytest.approx(state["time"])
    assert resumed["piece"]["drop_accum"] == pytest.approx(accumulator)
    tetris.step_tetris(resumed, dt=1 / 144)
    assert resumed["piece"]["drop_accum"] > accumulator


def test_pause_during_lock_does_not_drop_instantly():
    state = tetris.create_state(seed=7, rules={
        "gravity_rows_per_sec": 60, "lock_delay": 0.5})
    while not state["lock"]["active"]:
        tetris.step_tetris(state, dt=0.002)
    tetris.step_tetris(state, dt=0.25)  # half the window elapsed
    resumed = tetris.resume_tetris(tetris.pause_tetris(state))
    for _ in range(int(0.2 / 0.002)):
        tetris.step_tetris(resumed, dt=0.002)
    assert resumed["stats"]["locks"] == 0  # 0.45 s < 0.5 s
    for _ in range(int(0.1 / 0.002)):
        tetris.step_tetris(resumed, dt=0.002)
    assert resumed["stats"]["locks"] == 1


# ---------------------------------------------------------------------------
# 6. Hold swap is atomic and one Hold per spawn.
# ---------------------------------------------------------------------------

def test_second_hold_is_refused():
    result = tetris.tetris_hold_swap_atomic(
        state=tetris.create_state(seed=11), requests=[{"id": 1}, {"id": 2}])
    assert result["applied"][0]["applied"] is True
    assert result["applied"][1]["applied"] is False
    assert result["applied"][1]["reason"] == "hold_used"
    assert len(result["bag"]["queue"]) >= 3


def test_hold_swap_consumes_one_bag_piece_only():
    state = tetris.create_state(seed=11)
    draws_before = state["bag"]["draws"]
    tetris.tetris_hold_swap_atomic(state=state, requests=[{"id": 1}])
    assert state["bag"]["draws"] == draws_before + 1
    assert state["hold_used"] is True


# ---------------------------------------------------------------------------
# Cross-cutting: identical board at identical physics time.
# ---------------------------------------------------------------------------

def _simulate(fps, seconds):
    state = tetris.create_state(seed=99, rules={"gravity_rows_per_sec": 8})
    dt = 1.0 / fps
    for _ in range(int(seconds * fps)):
        tetris.step_tetris(state, dt=dt)
    return state


def test_30fps_and_144fps_reach_same_board():
    slow = _simulate(30, 60)
    fast = _simulate(144, 60)
    assert slow["board"] == fast["board"]
    assert slow["stats"]["pieces"] == fast["stats"]["pieces"]
    assert slow["stats"]["locks"] == fast["stats"]["locks"]


def test_validate_and_audit_seed_replay():
    state = tetris.create_state(seed=2024)
    assert tetris.validate_tetris(state=state)["ok"] is True
    assert tetris.audit_tetris(state=state)["ok"] is True
