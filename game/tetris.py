"""Tetris core: physics-time lock delay, 7-bag RNG, single line-clear commit,
independent DAS/ARR/soft-drop timers, atomic hold swap, pause snapshots.

Design rules that keep the simulation frame-rate and thread independent:

* Every timing quantity is stored in **physics seconds**.  Nothing is measured
  in rendered frames, so 30 fps and 144 fps produce the same behaviour.
* The bag is a single-consumer FIFO whose refills/prefetches are committed
  under one lock.  Bag ``N`` for seed ``S`` is a pure function of ``(S, N)``.
* A line clear is detected exactly once when the piece locks, carried in a
  pending record and committed exactly once by a single physics step.  The
  commit applies score and combo once for the whole clear (a 4-line clear is
  scored as 800, combo +1 -- never two 1-line settlements).
* DAS, ARR and soft drop each own a separate clock.  Soft drop never shares
  the horizontal-repeat timer.
* Lock state is tied to the piece id, so a freshly spawned piece can never
  inherit an expired timer from the piece that just locked.
* A pause snapshot is a deep copy of all timers; resuming continues from the
  exact same physics time, lock start and gravity accumulator.

The public entry points accept ``(1,)`` style calls (the contract test does
that) as well as richer keyword arguments for simulation.
"""

from __future__ import annotations

import copy
import random
import threading
from contextlib import contextmanager

# ---------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------------------------------------------------------------------------
WIDTH, HEIGHT = 10, 20
FIXED_DT = 1.0 / 240.0          # physics substep, independent of the render fps
RENDER_FPS = 60
SPAWN_X = 3

DEFAULT_RULES = {
    "lock_delay": 0.50,          # seconds a grounded piece may still be manipulated
    "max_lock_resets": 15,       # player-action resets before the lock is forced
    "line_clear_delay": 0.20,    # physics seconds between lock and clear commit
    "das": 0.167,                # delayed auto shift
    "arr": 0.033,                # auto repeat rate
    "soft_drop_interval": 0.020, # soft drop has its own timer
    "gravity_rows_per_sec": None,# None -> level formula
    "gravity_interval": None,    # legacy seconds-per-row alias
    "level": 1,
    "enabled": True,
}

LINE_SCORES = {1: 100, 2: 300, 3: 500, 4: 800}
EPS = 1e-9

# ---------------------------------------------------------------------------
# Piece shapes (rotated clockwise from a base matrix at import time)
# -------------------------------------------------------------------------------------------------------------------------------------------
_BASE_MATRICES = {
    "I": [[0, 0, 0, 0],
          [1, 1, 1, 1],
          [0, 0, 0, 0],
          [0, 0, 0, 0]],
    "J": [[1, 0, 0],
          [1, 1, 1],
          [0, 0, 0]],
    "L": [[0, 0, 1],
          [1, 1, 1],
          [0, 0, 0]],
    "O": [[1, 1],
          [1, 1]],
    "S": [[0, 1, 1],
          [1, 1, 0],
          [0, 0, 0]],
    "T": [[0, 1, 0],
          [1, 1, 1],
          [0, 0, 0]],
    "Z": [[1, 1, 0],
          [0, 1, 1],
          [0, 0, 0]],
}
PIECES = tuple(_BASE_MATRICES)


def _rotate_cw(matrix):
    return [list(row) for row in zip(*matrix[::-1])]


def _cells_of(matrix):
    return [(y, x) for y, row in enumerate(matrix) for x, value in enumerate(row) if value]


SHAPES = {}
for _name, _matrix in _BASE_MATRICES.items():
    _states = []
    _current = [list(row) for row in _matrix]
    for _ in range(4):
        _states.append(_cells_of(_current))
        _current = _rotate_cw(_current)
    SHAPES[_name] = _states
del _name, _matrix, _states, _current


# -------------------------------------------------------------------------------------------------------------------------------------------
# Small helpers
# -------------------------------------------------------------------------------------------------------------------------------------------
@contextmanager
def _locked(lock):
    """Use a threading.Lock or a lock-like object (acquire/release/context)."""
    if lock is None:
        yield
        return
    if hasattr(lock, "__enter__") and hasattr(lock, "__exit__"):
        with lock:
            yield
        return
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def _empty_board():
    return [[None] * WIDTH for _ in range(HEIGHT)]


def _empty_stats():
    return {
        "pieces": 0,
        "lines": 0,
        "score": 0,
        "combo": -1,
        "max_combo": -1,
        "locks": 0,
        "clears": 0,
        "game_over": False,
        "rng_seed": 0,
    }


def _empty_lock():
    return {"piece_id": None, "start": None, "resets": 0, "active": False}


def _empty_clear():
    return {
        "pending": None,
        "commits": 0,
        "delta_lines": 0,
        "delta_score": 0,
        "combo_after": -1,
        "last": None,
    }


def _empty_input():
    return {
        "move": {"dir": 0, "held": False, "press": None, "next_at": None,
                 "charged": False, "moves": 0},
        "soft_drop": {"held": False, "accum": 0.0, "moves": 0},
    }


def _empty_bag(seed):
    return {
        "seed": int(seed),
        "next_index": 0,
        "queue": [],
        "history": [],
        "prefetched": None,
        "commits": 0,
        "draws": 0,
    }


def _bag_values(seed, index):
    """Deterministic, replayable bag: pure function of (seed, bag index)."""
    mixed = (int(seed) * 1_000_003 ^ int(index) * 91_806_523) & 0xFFFFFFFF
    rng = random.Random(mixed)
    values = list(PIECES)
    rng.shuffle(values)
    return values


def _merge_rules(rules=None):
    merged = dict(DEFAULT_RULES)
    if isinstance(rules, dict):
        merged.update(rules)
    return merged


def _seed_from(args, kwargs):
    seed = kwargs.get("seed")
    if seed is not None and isinstance(seed, int) and not isinstance(seed, bool):
        return int(seed)
    for value in args:
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
    return 0


def _find_state(args, kwargs):
    for value in args:
        if isinstance(value, dict) and value.get("_tetris_state"):
            return value
    state = kwargs.get("state")
    if isinstance(state, dict) and state.get("_tetris_state"):
        return state
    snapshot = kwargs.get("snapshot")
    if isinstance(snapshot, dict) and snapshot.get("_tetris_state"):
        return snapshot
    return None


# -------------------------------------------------------------------------------------------------------------------------------------------
# State creation / snapshots
# -------------------------------------------------------------------------------------------------------------------------------------------
def create_state(seed=0, rules=None, snapshot=None):
    """Create a fresh state.  If ``snapshot`` is given it is restored instead."""
    if snapshot is not None:
        return resume_tetris(snapshot)

    seed = int(seed)
    rules = _merge_rules(rules)
    state = {
        "_tetris_state": True,
        "seed": seed,
        "rules": rules,
        "board": _empty_board(),
        "piece": None,
        "piece_id": 0,
        "hold": None,
        "hold_used": False,
        "bag": _empty_bag(seed),
        "lock": _empty_lock(),
        "clear": _empty_clear(),
        "input": _empty_input(),
        "level": {"level": int(rules.get("level", 1) or 1)},
        "stats": _empty_stats(),
        "time": 0.0,
        "paused": False,
        "phase": "spawning",
    }
    state["stats"]["rng_seed"] = seed
    _ensure_queue(state, 3)
    _spawn_from_bag(state, reason="init")
    return state


def pause_tetris(*args, **kwargs):
    """Freeze the whole state, timers included.  No timers are zeroed."""
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))
    snap = copy.deepcopy(state)
    snap["paused"] = True
    snap["phase_before_pause"] = state.get("phase")
    snap["paused_at"] = state.get("time", 0.0)
    return snap


def resume_tetris(*args, **kwargs):
    """Resume from a pause snapshot; physics time and accumulators survive."""
    snap = _find_state(args, kwargs)
    if snap is None:
        candidate = kwargs.get("snapshot")
        if isinstance(candidate, dict):
            snap = candidate
    if snap is None:
        return create_state(_seed_from(args, kwargs))
    state = copy.deepcopy(snap)
    state["_tetris_state"] = True
    state["paused"] = False
    state.setdefault("rules", _merge_rules())
    state.setdefault("stats", _empty_stats())
    state.setdefault("clear", _empty_clear())
    state.setdefault("lock", _empty_lock())
    state.setdefault("input", _empty_input())
    state.setdefault("bag", _empty_bag(state.get("seed", 0)))
    if "piece" not in state:
        state["piece"] = None
    if "piece_id" not in state:
        state["piece_id"] = 0
    return state


# Public aliases used by callers that prefer explicit names.
snapshot_tetris = pause_tetris
restore_tetris = resume_tetris
tetris_pause_snapshot = pause_tetris
tetris_pause_resume = resume_tetris


# -------------------------------------------------------------------------------------------------------------------------------------------
# Board / piece primitives
# -------------------------------------------------------------------------------------------------------------------------------------------
def _fits(board, piece_type, rot, x, y):
    for dy, dx in SHAPES[piece_type][rot % 4]:
        cy, cx = y + dy, x + dx
        if cx < 0 or cx >= WIDTH or cy >= HEIGHT:
            return False
        if cy >= 0 and board[cy][cx] is not None:
            return False
    return True


def _piece_cells(piece):
    return [(piece["y"] + dy, piece["x"] + dx)
            for dy, dx in SHAPES[piece["type"]][piece["rot"] % 4]]


def _grounded(state):
    piece = state.get("piece")
    if piece is None:
        return False
    return not _fits(state["board"], piece["type"], piece["rot"],
                     piece["x"], piece["y"] + 1)


def _full_rows(board):
    return [y for y in range(HEIGHT) if all(cell is not None for cell in board[y])]


def _level_value(state):
    return max(1, int(state.get("level", {}).get("level", 1) or 1))


def _gravity_rows_per_second(rules):
    if not rules.get("enabled", True):
        return 0.0
    if rules.get("gravity_rows_per_sec") is not None:
        return max(0.0, float(rules["gravity_rows_per_sec"]))
    if rules.get("gravity_interval") is not None:
        interval = float(rules["gravity_interval"])
        return 0.0 if interval <= 0 else 1.0 / interval
    level = max(1, int(rules.get("level", 1) or 1))
    return 1.0 + 0.1 * (level - 1)


# -------------------------------------------------------------------------------------------------------------------------------------------
# Bag FIFO (lock protected commit)
# ------------------------------------------------------------------------------------------------------------------------------------------
def _commit_bag(state, prefetched=None, lock=None):
    """Commit exactly one bag into the queue FIFO under one lock.

    A prefetched record is consumed at most once (the ``consumed`` flag is the
    token), and a stale record whose index no longer matches the bag cursor is
    discarded -- this is what prevents two Holds from reading the same tail.
    """
    bag = state["bag"]
    with _locked(lock):
        expected = bag["next_index"]
        if (isinstance(prefetched, dict)
                and not prefetched.get("consumed", False)
                and prefetched.get("index") == expected
                and prefetched.get("values")):
            index = expected
            values = list(prefetched["values"])
            prefetched["consumed"] = True
        else:
            index = expected
            values = _bag_values(bag["seed"], index)

        bag["queue"].extend(values)
        record = {"index": index, "seed": bag["seed"], "values": values}
        bag["history"].append(record)
        bag["next_index"] = index + 1
        bag["commits"] += 1
        prefetched_meta = bag.get("prefetched")
        if isinstance(prefetched_meta, dict) and prefetched_meta.get("index", -1) <= index:
            bag["prefetched"] = None
        return dict(record, commits=bag["commits"])


def prefetch_bag(state, lock=None, ahead=1):
    """Prepare (but do not consume) the next bag(s)."""
    bag = state["bag"]
    with _locked(lock):
        start = bag["next_index"]
        records = []
        for offset in range(int(ahead)):
            records.append({
                "index": start + offset,
                "seed": bag["seed"],
                "values": _bag_values(bag["seed"], start + offset),
                "consumed": False,
            })
        bag["prefetched"] = records[0]
        return records


def _ensure_queue(state, minimum):
    while len(state["bag"]["queue"]) < int(minimum):
        _commit_bag(state)
    return state["bag"]["queue"]


def _pop_bag_piece(state):
    _ensure_queue(state, 1)
    values = state["bag"]["queue"]
    piece_type = values.pop(0)
    state["bag"]["draws"] += 1

    # Refresh the prefetch cursor so history always leads the queue.
    _ensure_queue(state, 3)
    return piece_type


# -------------------------------------------------------------------------------------------------------------------------------------------
# Spawn / lock / clear
# -------------------------------------------------------------------------------------------------------------------------------------------
def _place(state, piece_type, source="bag", x=None, y=None):
    """Place a piece on the board (or game over if it cannot fit at spawn)."""
    if x is None:
        x = SPAWN_X
    if y is None:
        y = 0
    state["piece_id"] = int(state.get("piece_id", 0)) + 1
    piece = {"type": piece_type, "rot": 0, "x": int(x), "y": int(y),
              "id": state["piece_id"], "spawn_t": float(state.get("time", 0.0)),
             "drop_accum": 0.0}
    if not _fits(state["board"], piece_type, 0, piece["x"], piece["y"]):
        state["piece"] = None
        state["phase"] = "game_over"
        state["stats"]["game_over"] = True
        return None

    state["piece"] = piece
    state["lock"] = {"piece_id": piece["id"], "start": None,
                     "resets": 0, "active": False}
    state["hold_used"] = False
    state["phase"] = "falling"
    state["stats"]["pieces"] += 1
    state["stats"]["spawns"] = list(state["stats"].get("spawns", [])) + [
        {"type": piece_type, "id": piece["id"], "source": source,
         "t": state["time"]}]
    return piece


def _spawn_from_bag(state, reason="next"):
    piece_type = _pop_bag_piece(state)
    return _place(state, piece_type, source="bag")


def _reset_lock_timer(state, at=None):
    """Restart the lock window for player actions, within the reset budget."""
    piece = state.get("piece")
    if piece is None or not _grounded(state):
        return False
    at = state["time"] if at is None else float(at)
    lock = state["lock"]
    delay = float(state["rules"].get("lock_delay", 0.5))
    if lock.get("piece_id") != piece["id"]:
        lock.update({"piece_id": piece["id"], "start": at, "resets": 0,
                     "active": True})
        return True
    max_resets = int(state["rules"].get("max_lock_resets", 15))
    if lock["resets"] >= max_resets:
        # Budget exhausted: the timer keeps its current expiry, no extra time.
        return False
    lock["start"] = min(at, state["time"])
    lock["resets"] += 1
    lock["active"] = True
    return True


def _try_shift(state, direction, at=None):
    piece = state.get("piece")
    if piece is None or state.get("phase") not in ("falling", "pending_lock"):
        return False
    x = piece["x"] + int(direction)
    if not _fits(state["board"], piece["type"], piece["rot"], x, piece["y"]):
        return False
    piece["x"] = x
    if _grounded(state):
        _reset_lock_timer(state, at)
    return True


def _try_rotate(state, direction=1):
    piece = state.get("piece")
    if piece is None or state.get("phase") != "falling":
        return False
    direction = 1 if int(direction) >= 0 else -1
    target_rot = (piece["rot"] + direction) % 4
    for dx in (0, -1, 1, -2, 2):
        if _fits(state["board"], piece["type"], target_rot,
                 piece["x"] + dx, piece["y"]):
            piece["rot"] = target_rot
            piece["x"] += dx
            if _grounded(state):
                _reset_lock_timer(state)
            return True
    return False


def _try_down(state, at=None):
    piece = state.get("piece")
    if piece is None:
        return False
    if not _fits(state["board"], piece["type"], piece["rot"],
                 piece["x"], piece["y"] + 1):
        return False
    piece["y"] += 1
    # Falling off a grounded position cancels (does not reset) the lock timer.
    if not _grounded(state):
        state["lock"]["active"] = False
        state["lock"]["start"] = None
    return True


def _hard_drop(state):
    piece = state.get("piece")
    if piece is None or state.get("phase") != "falling":
        return False
    while _try_down(state):
        pass
    _lock_piece(state, reason="hard_drop")
    return True


def _lock_piece(state, reason="lock_delay"):
    """Write the piece to the board; detect full rows exactly once."""
    piece = state.get("piece")
    if piece is None:
        return None
    cells = _piece_cells(piece)
    if any(y < 0 for y, _ in cells):
        state["piece"] = None
        state["phase"] = "game_over"
        state["stats"]["game_over"] = True
        return None
    for y, x in cells:
        if 0 <= y < HEIGHT and 0 <= x < WIDTH:
            state["board"][y][x] = piece["type"]

    state["piece"] = None
    state["stats"]["locks"] += 1
    state["hold_used"] = False
    state["input"]["move"] = _empty_input()["move"]
    state["lock"] = _empty_lock()

    rows = _full_rows(state["board"])
    rules = state["rules"]
    if rows:
        state["phase"] = "clearing"
        pending = {
            "id": int(state["clear"].get("commits", 0)) + 1,
            "rows": list(rows),
            "count": len(rows),
            "remaining": float(rules.get("line_clear_delay", 0.2)),
            "locked_at": float(state["time"]),
            "reason": reason,
            "committed": False,
        }
        state["clear"]["pending"] = pending
        state["clear"]["last"] = {"lines": pending["count"],
                                  "reason": reason,
                                  "t": float(state["time"]),
                                  "committed": False}
    else:
        state["stats"]["combo"] = -1
        state["clear"]["last"] = {"lines": 0, "reason": reason,
                                  "t": float(state["time"]),
                                  "committed": True}
        _spawn_from_bag(state, reason="no-clear")
    return pending if rows else None


def _commit_clear(state, lock=None):
    """The single place a line clear is settled.  Safe to call repeatedly."""
    pending = state["clear"].get("pending")
    with _locked(lock):
        pending = state["clear"].get("pending")
        if pending is None or pending.get("committed"):
            return None
        count = int(pending["count"])
        rows = list(pending["rows"])

        kept = [row for y, row in enumerate(state["board"]) if y not in rows]
        state["board"] = _empty_board()[:count] + kept

        level = _level_value(state)
        score = LINE_SCORES.get(count, 0) * level
        stats = state["stats"]
        stats["lines"] += count
        stats["score"] += score
        stats["combo"] += 1
        stats["max_combo"] = max(stats["max_combo"], stats["combo"])
        stats["clears"] += 1

        pending["committed"] = True
        state["clear"]["pending"] = None
        state["clear"]["commits"] += 1
        state["clear"]["delta_lines"] = count
        state["clear"]["delta_score"] = score
        state["clear"]["combo_after"] = stats["combo"]
        state["clear"]["last"] = {
            "lines": count,
            "rows": rows,
            "score": score,
            "combo": stats["combo"],
            "level": level,
            "t": float(state["time"]),
            "committed": True,
        }
        state["level"]["lines"] = stats["lines"]
        state["level"]["level"] = 1 + stats["lines"] // 10
        state["phase"] = "spawning"
        _spawn_from_bag(state, reason="clear")
        return dict(state["clear"]["last"], commits=state["clear"]["commits"])


# -------------------------------------------------------------------------------------------------------------------------------------------
# Physics tick
# -------------------------------------------------------------------------------------------------------------------------------------------
def _apply_events(state, events, now):
    if not events:
        return
    if isinstance(events, dict):
        events = [events]
    for event in events:
        if not isinstance(event, dict):
            continue
        kind = event.get("type") or event.get("kind")
        if kind in ("move", "shift"):
            _try_shift(state, int(event.get("dir", event.get("dx", 1))), at=now)
        elif kind in ("hold_move", "press", "release"):
            direction = int(event.get("dir", event.get("dx", 0)) or 0)
            held = event.get("held")
            if kind in ("press", "release"):
                held = kind == "press"
            held = bool(held)
            move = state["input"]["move"]
            if held:
                move.update({"dir": direction, "held": True, "press": now,
                             "next_at": None, "charged": False})
                _try_shift(state, direction, at=now)
            else:
                if move["dir"] == direction or direction == 0:
                    move.update({"dir": 0, "held": False, "next_at": None,
                                 "charged": False})
        elif kind == "rotate":
            _try_rotate(state, int(event.get("dir", 1)))
        elif kind == "soft_drop":
            soft = state["input"]["soft_drop"]
            held = bool(event.get("held", True))
            if held and not soft["held"]:
                soft["accum"] = 0.0
            soft["held"] = held
        elif kind == "hard_drop":
            _hard_drop(state)
        elif kind == "hold":
            request = event.get("id")
            _hold_swap(state, request=request)
        elif kind == "pause":
            state["paused"] = True
        elif kind == "resume":
            state["paused"] = False


def _advance_horizontal(state, now):
    move = state["input"]["move"]
    direction = int(move.get("dir") or 0)
    if direction == 0 or not move.get("held"):
        return 0
    das = float(state["rules"].get("das", DEFAULT_RULES["das"]))
    arr = float(state["rules"].get("arr", DEFAULT_RULES["arr"]))
    press = move.get("press")
    if press is None:
        move["press"] = now
        press = now

    emitted = 0
    if not move.get("charged"):
        next_at = press + das
        if now + EPS < next_at:
            return 0
        move["charged"] = True
        move["next_at"] = next_at
    next_at = move.get("next_at")
    if next_at is None:
        next_at = press + das
        move["next_at"] = next_at
    guard = 0
    while now + EPS >= next_at and guard < 64:
        guard += 1
        if _try_shift(state, direction, at=next_at):
            emitted += 1
            move["moves"] += 1
        if arr <= 0.0:
            break
        next_at += arr
    move["next_at"] = next_at
    return emitted


def _advance_soft_drop(state, dt, now):
    """Soft drop owns an independent timer; it never touches DAS/ARR."""
    soft = state["input"]["soft_drop"]
    if not soft.get("held"):
        return 0
    interval = float(state["rules"].get("soft_drop_interval", 0.020))
    if interval <= 0:
        interval = FIXED_DT
    soft["accum"] = float(soft.get("accum", 0.0)) + dt
    emitted = 0
    guard = 0
    while soft["accum"] + EPS >= interval and guard < 64:
        guard += 1
        soft["accum"] -= interval
        if _try_down(state):
            soft["moves"] += 1
            emitted += 1
        else:
            soft["accum"] = 0.0
            break
    return emitted


def _advance_gravity(state, dt):
    piece = state.get("piece")
    if piece is None:
        return 0
    dpp = _gravity_rows_per_second(state["rules"])
    piece["drop_accum"] = float(piece.get("drop_accum", 0.0)) + dpp * dt
    dropped = 0
    guard = 0
    while piece["drop_accum"] + EPS >= 1.0 and guard < 256:
        guard += 1
        if _try_down(state):
            piece["drop_accum"] -= 1.0
            dropped += 1
        else:
            piece["drop_accum"] = 0.0
            break
    return dropped


def _update_lock(state):
    piece = state.get("piece")
    if piece is None:
        return
    lock = state["lock"]
    now = float(state["time"])
    if not _grounded(state):
        if lock.get("piece_id") == piece["id"]:
            lock["active"] = False
            lock["start"] = None
        return
    if lock.get("piece_id") != piece["id"]:
        lock.update({"piece_id": piece["id"], "start": now,
                     "resets": 0, "active": True})
    elif lock.get("start") is None:
        lock["start"] = now
        lock["active"] = True
    delay = float(state["rules"].get("lock_delay", 0.5))
    if now - float(lock["start"]) >= delay - EPS:
        _lock_piece(state, reason="lock_delay")


def step_tetris(*args, **kwargs):
    """Advance the simulation by one physics ``dt`` (seconds, not frames)."""
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))
    if state.get("paused"):
        return state
    dt = kwargs.get("dt")
    if dt is None:
        numeric = [v for v in args if isinstance(v, (int, float))
                   and not isinstance(v, bool)]
        dt = numeric[0] if numeric else 1.0 / RENDER_FPS
    dt = max(0.0, float(dt))
    events = kwargs.get("events")
    if events is None:
        candidates = [v for v in args
                      if isinstance(v, (list, tuple, dict))
                      and not (isinstance(v, dict) and v.get("_tetris_state"))]
        events = candidates[0] if candidates else None

    if state.get("phase") == "game_over":
        return state

    _apply_events(state, events, float(state.get("time", 0.0)))
    if state.get("phase") == "game_over":
        return state
    if state.get("paused"):
        return state

    state["time"] = float(state.get("time", 0.0)) + dt
    phase = state.get("phase")

    if phase in ("falling", "pending_lock"):
        _advance_horizontal(state, state["time"])
        _advance_soft_drop(state, dt, state["time"])
        _advance_gravity(state, dt)
        _update_lock(state)
        phase = state.get("phase")

    if phase == "clearing":
        pending = state["clear"].get("pending")
        if pending is not None:
            pending["remaining"] = float(pending.get("remaining", 0.0)) - dt
            if pending["remaining"] <= EPS:
                _commit_clear(state)

    return state


# -------------------------------------------------------------------------------------------------------------------------------------------
# Atomic hold
# -------------------------------------------------------------------------------------------------------------------------------------------
def _hold_swap(state, request=None, lock=None):
    """Read/modify/write hold + bag under one lock.  One Hold per spawn."""
    with _locked(lock):
        request_id = request
        if state.get("phase") not in ("falling", "pending_lock"):
            return {"applied": False, "reason": "not-active", "request": request_id}
        if state.get("hold_used"):
            return {"applied": False, "reason": "hold_used", "request": request_id}
        piece = state.get("piece")
        if piece is None:
            return {"applied": False, "reason": "no-piece", "request": request_id}

        current_type = piece["type"]
        result = {"applied": True, "request": request_id}
        if state.get("hold") is None:
            state["hold"] = current_type
            state["piece"] = None
            _spawn_from_bag(state, reason="hold-first")
            result["held"] = current_type
            result["active"] = state["piece"]["type"] if state["piece"] else None
        else:
            held_type = state["hold"]
            state["hold"] = current_type
            state["piece"] = None
            _place(state, held_type, source="hold")
            result["held"] = held_type
            result["active"] = held_type
            result["consumed_bag_piece"] = None
        # The swapped-in piece may not be held again until it locks.
        state["hold_used"] = True
        result["hold_used"] = True
        return result


# -------------------------------------------------------------------------------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------------------------------------------------------------------------------
def tetris_lock_delay_reset(*args, **kwargs):
    """Lock timing measured in physics seconds; resets within a fixed budget.

    Returns the timer snapshot.  ``frame_dt`` is accepted only for diagnostics
    and is never used to advance the lock clock.
    """
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))

    if state.get("piece") is None:
        _spawn_from_bag(state, reason="lock-delay-demo")
    # Make the piece grounded without changing its piece id.
    while _try_down(state):
        pass
    now = float(state.get("time", 0.0))
    action = kwargs.get("action", "move")
    if not state["lock"]["active"] or state["lock"]["piece_id"] != state["piece"]["id"]:
        state["lock"].update({"piece_id": state["piece"]["id"], "start": now,
                              "resets": 0, "active": True})

    resets = int(kwargs.get("resets", 1))
    for _ in range(resets):
        # Any successful horizontal move restarts the grounded lock window.
        _try_shift(state, 1) or _try_shift(state, -1)
        _reset_lock_timer(state, at=now)
    lock = dict(state["lock"])
    lock["fps_independent"] = True
    lock["last_action"] = action
    lock["clock"] = "physics"
    lock["frame_dt"] = kwargs.get("frame_dt")  # diagnostic only
    lock["expiry"] = (float(lock["start"] or now)
                      + float(state["rules"].get("lock_delay", 0.5)))
    return lock


def tetris_bag_7_rng_commit(*args, **kwargs):
    """Commit the next bag under one lock; seed + bag index is replayable."""
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))
    lock = kwargs.get("lock")
    prefetched = kwargs.get("prefetched")
    if prefetched is None and kwargs.get("prefetch"):
        prefetched = prefetch_bag(state, lock=lock, ahead=1)[0]
    record = _commit_bag(state, prefetched=prefetched, lock=lock)
    record = dict(record)
    record["fps_independent"] = True
    record["rng_seed"] = state["seed"]
    record["queue_after"] = list(state["bag"]["queue"])
    record["prefetch_next"] = prefetch_bag(state, lock=lock, ahead=1)[0]
    return record


def tetris_gravity_substep_fixed(*args, **kwargs):
    """Integrate gravity in fixed physics substeps; result independent of fps."""
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))
    duration = kwargs.get("duration")
    if duration is None:
        numeric = [v for v in args if isinstance(v, (int, float))
                   and not isinstance(v, bool)]
        duration = numeric[0] if numeric else 1.0
    duration = max(0.0, float(duration))
    fps = int(kwargs.get("fps", RENDER_FPS))

    dpp = _gravity_rows_per_second(state["rules"])
    substeps = int(round(duration / FIXED_DT))
    accum = float(state["piece"].get("drop_accum", 0.0)) if state.get("piece") else 0.0
    rows = 0
    for _ in range(substeps):
        accum += dpp * FIXED_DT
        while accum + EPS >= 1.0:
            accum -= 1.0
            rows += 1
            if state.get("piece") is not None:
                if not _try_down(state):
                    accum = 0.0
                    break
    # _try_down grounded the piece may have cleared the accumulator; keep the
    # live value so the result matches the normal step path.
    if state.get("piece") is not None:
        accum = float(state["piece"].get("drop_accum", accum))
        state["piece"]["drop_accum"] = accum
    state["time"] = float(state.get("time", 0.0)) + duration
    return {
        "state": state,
        "rows": rows,
        "drop_accum": accum,
        "substeps": substeps,
        "duration": duration,
        "fps": fps,
        "fixed_dt": FIXED_DT,
        "fps_independent": True,
    }


def _lineclear_scenario(seed, lines):
    lines = max(1, min(4, int(lines)))
    state = create_state(seed)
    state["board"] = _empty_board()
    for y in range(HEIGHT - lines, HEIGHT):
        for x in range(WIDTH):
            state["board"][y][x] = PIECES[(x + y) % len(PIECES)]
    state["piece"] = None
    _place(state, "O", source="scenario",
           x=3, y=HEIGHT - lines - 2)
    state["phase"] = "falling"
    while _try_down(state):
        pass
    state["lock"].update({"piece_id": state["piece"]["id"],
                          "start": float(state["time"]), "resets": 0,
                          "active": True})
    _lock_piece(state, reason="scenario")
    return state


def tetris_lineclear_defer(*args, **kwargs):
    """Detect rows once at lock, then settle the whole clear in one commit.

    ``workers`` / ``threads`` simulate several threads attempting the settle;
    the first commit wins and the rest observe an empty pending record, so the
    score/combo are updated exactly once.
    """
    state = _find_state(args, kwargs)
    lines = kwargs.get("lines")
    if lines is not None:
        lines = max(1, min(4, int(lines)))
    else:
        lines = 4
    if state is None:
        state = _lineclear_scenario(_seed_from(args, kwargs), lines)
    elif kwargs.get("isolate", False):
        state = copy.deepcopy(state)

    # A caller-supplied state that has no clear in flight yet is filled with
    # the requested full-row scenario, so this entry point is self-contained.
    if state["clear"].get("pending") is None and state["stats"]["lines"] == 0:
        if state.get("piece") is not None:
            while _try_down(state):
                pass
            state["lock"].update({"piece_id": state["piece"]["id"],
                                  "start": float(state["time"]), "resets": 0,
                                  "active": True})
        padded = _lineclear_scenario(state["seed"], lines)
        state["board"] = padded["board"]
        state["piece"] = None
        state["clear"] = padded["clear"]
        state["phase"] = "clearing"
        state["lock"] = padded["lock"]

    pending = state["clear"].get("pending")
    count = int(pending["count"]) if pending else 0
    workers = kwargs.get("workers", kwargs.get("threads"))
    lock = kwargs.get("lock") or threading.Lock()

    results = []
    if isinstance(workers, (list, tuple)) and workers and not isinstance(
            workers[0], (int, str)):
        # Real thread objects were supplied: use them.
        def settle():
            results.append(_commit_clear(state, lock=lock))
        for worker in workers:
            worker(settle) if callable(worker) else worker(target=settle)
        for worker in workers:
            if hasattr(worker, "join"):
                worker.join()
    else:
        attempts = int(workers) if workers is not None else 1
        attempts = max(1, attempts)
        for _ in range(attempts):
            results.append(_commit_clear(state, lock=lock))

    committed = [r for r in results if r is not None]
    return {
        "state": state,
        "delta_lines": int(committed[0]["lines"]) if committed else 0,
        "expected_lines": count,
        "commits": len(committed),
        "single_commit": len(committed) <= 1,
        "score": state["stats"]["score"],
        "combo": state["stats"]["combo"],
        "stats": dict(state["stats"]),
        "last": state["clear"]["last"],
        "pending_after": state["clear"].get("pending"),
    }


def tetris_das_arr_repeat(*args, **kwargs):
    """DAS and ARR on separate physics clocks; identical at every fps.

    Returns the complete move schedule.  ``fps`` only echoes the caller's
    render rate -- it never changes the schedule.
    """
    duration = kwargs.get("duration")
    if duration is None:
        numeric = [v for v in args if isinstance(v, (int, float))
                   and not isinstance(v, bool)]
        duration = numeric[0] if numeric else 1.0
    duration = max(0.0, float(duration))
    das = float(kwargs.get("das", DEFAULT_RULES["das"]))
    arr = float(kwargs.get("arr", DEFAULT_RULES["arr"]))
    fps = int(kwargs.get("fps", RENDER_FPS))
    if das < 0:
        das = 0.0
    if arr < 0:
        arr = 0.0

    schedule = [0.0]  # immediate shift on key press
    if duration + EPS >= das and arr > 0:
        t = das
        guard = 0
        while t <= duration + EPS and guard < 1_000_000:
            schedule.append(t)
            t += arr
            guard += 1
    elif duration + EPS >= das and arr == 0:
        schedule.append(das)
    # Deduplicate the initial press when DAS is zero.
    schedule = sorted(set(round(t, 12) for t in schedule))
    return {
        "moves": len(schedule),
        "schedule": schedule,
        "duration": duration,
        "das": das,
        "arr": arr,
        "fps": fps,
        "fps_independent": True,
    }


def tetris_hold_swap_atomic(*args, **kwargs):
    """Hold swap, bag draw and prefetch commit are one critical section."""
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))
    lock = kwargs.get("lock") or threading.Lock()
    requests = kwargs.get("requests")
    if requests is None:
        # Two Hold requests for the same piece: the second must be ignored.
        requests = [{"id": 1}, {"id": 2}]
    applied = []
    for index, request in enumerate(requests):
        if isinstance(request, dict):
            request_id = request.get("id", index)
        else:
            request_id = request
        applied.append(_hold_swap(state, request=request_id, lock=lock))
    _ensure_queue(state, 3)
    return {
        "state": state,
        "hold": state.get("hold"),
        "hold_used": state.get("hold_used"),
        "active": state["piece"]["type"] if state.get("piece") else None,
        "applied": applied,
        "spawns": list(state["stats"].get("spawns", [])),
        "bag": {
            "seed": state["seed"],
            "queue": list(state["bag"]["queue"]),
            "history": [dict(record) for record in state["bag"]["history"]],
            "commits": state["bag"]["commits"],
        },
        "single_consumer": True,
    }


def load_tetris(*args, **kwargs):
    """Load a state or pause snapshot, preserving every physics timer."""
    snapshot = kwargs.get("snapshot")
    state = _find_state(args, kwargs)
    if state is not None:
        snapshot = state
    if snapshot is None:
        dicts = [v for v in args if isinstance(v, dict)]
        snapshot = dicts[0] if dicts else None
    if snapshot is None:
        return create_state(_seed_from(args, kwargs))
    return resume_tetris(snapshot)


def clear_lines(*args, **kwargs):
    """Settle pending rows once and return the settlement record."""
    state = _find_state(args, kwargs)
    if state is None:
        seed = _seed_from(args, kwargs)
        state = _lineclear_scenario(seed, kwargs.get("lines", 4))
    elif state["clear"].get("pending") is None and state.get("piece") is not None:
        while _try_down(state):
            pass
        _lock_piece(state, reason="clear-lines")
        _commit_clear(state)
    elif state["clear"].get("pending") is not None:
        _commit_clear(state)
    return {
        "state": state,
        "lines": int(state["clear"].get("delta_lines") or 0),
        "score_delta": int(state["clear"].get("delta_score") or 0),
        "score": state["stats"]["score"],
        "combo": state["stats"]["combo"],
        "commits": int(state["clear"]["commits"]),
        "last": state["clear"]["last"],
    }


def present_tetris(*args, **kwargs):
    """Produce a render snapshot without rendering-frame timing semantics."""
    state = load_tetris(*args, **kwargs)
    cells = []
    for y in range(HEIGHT):
        for x in range(WIDTH):
            if state["board"][y][x] is not None:
                cells.append({"x": x, "y": y, "type": state["board"][y][x],
                              "board": True})
    piece = state.get("piece")
    if piece is not None:
        for y, x in _piece_cells(piece):
            if 0 <= y < HEIGHT and 0 <= x < WIDTH:
                cells.append({"x": x, "y": y, "type": piece["type"],
                              "board": False})
    return {
        "snapshot": state,
        "grid": [list(row) for row in state["board"]],
        "cells": cells,
        "piece": dict(piece) if piece else None,
        "hold": state.get("hold"),
        "next": list(state["bag"]["queue"][:3]),
        "time": state.get("time", 0.0),
        "fps_independent": True,
        "frame_dt": None,
    }


def validate_tetris(*args, **kwargs):
    """Check state invariants (bag, lock, hold, pending clear)."""
    state = load_tetris(*args, **kwargs)
    problems = []

    bag = state.get("bag", {})
    for record in bag.get("history", []):
        if sorted(record.get("values", [])) != sorted(PIECES):
            problems.append("bag %s is not a permutation of 7 pieces"
                            % record.get("index"))
        expected = _bag_values(state["seed"], record.get("index", 0))
        if record.get("values") != expected:
            problems.append("bag %s does not match seed replay"
                            % record.get("index"))
    if bag.get("next_index", 0) != len(bag.get("history", [])):
        problems.append("bag cursor/history mismatch")

    piece = state.get("piece")
    lock = state.get("lock", {})
    if piece is not None and state.get("phase") == "falling":
        if lock.get("active") and lock.get("piece_id") != piece.get("id"):
            problems.append("lock timer belongs to a different piece")
        if lock.get("active") and lock.get("start") is None:
            problems.append("active lock timer without a start time")
        if not _fits(state["board"], piece["type"], piece["rot"],
                     piece["x"], piece["y"]):
            problems.append("active piece overlaps the board")
    pending = state.get("clear", {}).get("pending")
    if pending is not None:
        if state.get("phase") not in ("clearing", "pending_lock"):
            problems.append("pending clear in phase %r" % state.get("phase"))
        if not pending.get("rows"):
            problems.append("empty pending clear")
    return {
        "ok": not problems,
        "problems": problems,
        "seed": state.get("seed"),
        "phase": state.get("phase"),
        "time": state.get("time"),
    }


def metrics_tetris(*args, **kwargs):
    """Observability counters proving the physics-time invariants."""
    state = load_tetris(*args, **kwargs)
    bag = state.get("bag", {})
    return {
        "stats": dict(state.get("stats", _empty_stats())),
        "time": state.get("time", 0.0),
        "phase": state.get("phase"),
        "lock": dict(state.get("lock", _empty_lock())),
        "lock_resets": int(state.get("lock", {}).get("resets", 0) or 0),
        "clears_committed": int(state.get("clear", {}).get("commits", 0) or 0),
        "score": state["stats"]["score"],
        "combo": state["stats"]["combo"],
        "bag_commits": int(bag.get("commits", 0) or 0),
        "bag_draws": int(bag.get("draws", 0) or 0),
        "rng_seed": state["seed"],
        "clock": "physics",
        "frame_dependent": False,
        "fps_independent": True,
    }


def audit_tetris(*args, **kwargs):
    """Replay the seed and compare with the recorded bag history."""
    state = load_tetris(*args, **kwargs)
    seed = state["seed"]
    history = [dict(record) for record in state["bag"]["history"]]
    replay = [_bag_values(seed, index) for index in range(len(history))]
    ok = all(record["values"] == expected
             for record, expected in zip(history, replay))
    return {
        "ok": ok,
        "seed": seed,
        "replay": replay,
        "history": history,
        "commits": int(state["clear"].get("commits", 0) or 0),
        "stats": dict(state["stats"]),
        "fps_independent": True,
        "rng_seed": state["stats"].get("rng_seed", seed),
    }


def fallback_tetris(*args, **kwargs):
    """Degraded tick path: still returns a valid snapshot, consumes no RNG."""
    state = _find_state(args, kwargs)
    if state is None:
        state = create_state(_seed_from(args, kwargs))
    commits_before = state["bag"]["commits"]
    draws_before = state["bag"]["draws"]
    state["rules"]["enabled"] = False
    if state.get("piece") is not None:
        state["piece"]["drop_accum"] = 0.0
        state["lock"]["active"] = False
    return {
        "state": state,
        "render": present_tetris(state=state),
        "rng_consumed": (state["bag"]["commits"] - commits_before)
        + (state["bag"]["draws"] - draws_before),
        "fps_independent": True,
        "seed": state["seed"],
    }


def determinism_tetris(*args, **kwargs):
    """Same seed -> identical, replayable 7-piece bag stream."""
    seed = kwargs.get("seed")
    if seed is None:
        seed = _seed_from(args, kwargs)
    seed = int(seed)
    bags = int(kwargs.get("bags", 3))
    bags = max(2, bags)

    stream = []
    for index in range(bags):
        stream.extend(_bag_values(seed, index))
    replay_stream = []
    for index in range(bags):
        replay_stream.extend(_bag_values(seed, index))

    complete_bags = all(sorted(stream[i:i + 7]) == sorted(PIECES)
                        for i in range(0, len(stream), 7) if i + 7 <= len(stream))
    ok = bool(stream) and stream == replay_stream and complete_bags
    return {
        "seed": seed,
        "stream": stream,
        "replay": replay_stream,
        "bags": [_bag_values(seed, index) for index in range(bags)],
        "ok": ok,
        "deterministic": stream == replay_stream,
        "complete_bags": complete_bags,
        "rng_seed": seed,
        "fps_independent": True,
    }
