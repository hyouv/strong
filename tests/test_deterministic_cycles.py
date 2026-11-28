"""Deterministic cycle masks must remove exact actions without corrupting legal prefixes."""
import copy

from stronghold_rl.codec import (
    ActionMaskSpec, NO_ARG, NUM_ACTION_TYPES, TYPE_BUY, TYPE_FREEZE, TYPE_MOVE, TYPE_READY,
)
from stronghold_rl.rollout import mask_repeated_cycle_actions


def _leaves(spec):
    result = set()
    for kind, enabled in enumerate(spec.type_mask_bytes):
        if not enabled:
            continue
        if kind not in spec.src_keys:
            result.add((kind, NO_ARG, NO_ARG, NO_ARG))
            continue
        assert spec.src_keys[kind]
        for src in spec.src_keys[kind]:
            if (kind, src) not in spec.tgt_keys:
                result.add((kind, src, NO_ARG, NO_ARG))
                continue
            assert spec.tgt_keys[kind, src]
            for tgt in spec.tgt_keys[kind, src]:
                key = kind, src, tgt
                if key not in spec.opt_bits:
                    result.add((*key, NO_ARG))
                else:
                    assert spec.opt_bits[key]
                    for opt in range(spec.opt_bits[key].bit_length()):
                        if spec.opt_bits[key] & (1 << opt):
                            result.add((*key, opt))
    return result


def test_exact_cycle_mask_preserves_other_actions_and_prunes_empty_prefixes():
    tm = bytearray(NUM_ACTION_TYPES)
    for kind in (TYPE_BUY, TYPE_FREEZE, TYPE_MOVE, TYPE_READY):
        tm[kind] = 1
    spec = ActionMaskSpec(
        bytes(tm), {TYPE_BUY: [1], TYPE_FREEZE: [2, 3], TYPE_MOVE: [10, 11]},
        {(TYPE_MOVE, 10): [20, 21], (TYPE_MOVE, 11): [20]},
        {(TYPE_MOVE, 10, 20): 0b1011, (TYPE_MOVE, 11, 20): 0b1}, 61,
    )
    original = copy.deepcopy(spec)
    before = _leaves(spec)
    cycle_actions = sorted(a for a in before if a[0] in (TYPE_MOVE, TYPE_FREEZE))
    # Every subset catches pruning errors at direction, target, source, and type levels.
    for selection in range(1 << len(cycle_actions)):
        banned = {action for i, action in enumerate(cycle_actions) if selection & (1 << i)}
        # Productive actions and stale tuples must never be removed by cycle masking.
        requested = banned | {(TYPE_BUY, 1, NO_ARG, NO_ARG), (TYPE_MOVE, 99, 99, 99)}
        masked, changed = mask_repeated_cycle_actions(spec, requested)
        assert _leaves(masked) == before - banned
        assert changed == bool(banned)
        assert spec == original


def test_cycle_mask_preserves_a_legal_action_when_no_alternative_exists():
    tm = bytearray(NUM_ACTION_TYPES)
    tm[TYPE_FREEZE] = 1
    spec = ActionMaskSpec(bytes(tm), {}, {}, {}, 61)
    freeze = (TYPE_FREEZE, NO_ARG, NO_ARG, NO_ARG)
    masked, changed = mask_repeated_cycle_actions(spec, {freeze})
    assert masked is spec and not changed
    tm[TYPE_READY] = 1
    with_ready = ActionMaskSpec(bytes(tm), {}, {}, {}, 61)
    masked, changed = mask_repeated_cycle_actions(with_ready, {freeze})
    assert changed
    assert _leaves(masked) == {(TYPE_READY, NO_ARG, NO_ARG, NO_ARG)}
