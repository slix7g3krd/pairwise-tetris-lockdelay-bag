import pytest
import game.tetris as mod

CASES = [
    ("tetris_lock_delay_reset", (1,)),
    ("tetris_bag_7_rng_commit", (1,)),
    ("tetris_gravity_substep_fixed", (1,)),
    ("tetris_lineclear_defer", (1,)),
    ("tetris_das_arr_repeat", (1,)),
    ("tetris_hold_swap_atomic", (1,)),
    ("load_tetris", (1,)),
    ("step_tetris", (1,)),
    ("clear_lines", (1,)),
    ("present_tetris", (1,)),
    ("validate_tetris", (1,)),
    ("metrics_tetris", (1,)),
    ("audit_tetris", (1,)),
    ("fallback_tetris", (1,)),
    ("determinism_tetris", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
