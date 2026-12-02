"""Different-size teacher/student training and compression contract."""
import copy
import math

import pytest
import torch

from stronghold_rl.bc import load_checkpoint, save_checkpoint
from stronghold_rl.codec import (
    CONT_DIM, NUM_ACTION_TYPES, NUM_CAT_FIELDS, NUM_SUB_OPTS, NUM_TOKENS, TYPE_BAND, TYPE_READY, ActionMaskSpec,
)
from stronghold_rl.distill_small import (
    STUDENT_CONFIG, STUDENT_PRESETS, distill_update, evaluate_student, label_teacher, main, scheduled_lr, student_fraction,
)
from stronghold_rl.model import PolicyConfig, StrongholdPolicyNet
from stronghold_rl.ppo import distillation_kl


@pytest.mark.parametrize("size,expected", [("1m", 996781), ("0.1m", 99325), ("0.1m-loop4", 99837), ("10k", 9889)])
def test_student_capacity_and_checkpoint_roundtrip(tmp_path, size, expected):
    config, budget = STUDENT_PRESETS[size]
    model = StrongholdPolicyNet(config=config)
    assert sum(p.numel() for p in model.parameters()) == expected <= budget
    path = tmp_path / "small.pt"
    save_checkpoint(model, path, {"update": 1})
    restored, extra = load_checkpoint(path, device="cpu")
    assert restored.cfg == config
    assert extra["update"] == 1
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("size", ["0.1m", "0.1m-loop4", "10k"])
def test_different_architectures_learn_soft_targets_without_changing_teacher(size):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    teacher = StrongholdPolicyNet(config=PolicyConfig(d_model=64, n_heads=4, n_layers=2, dim_ff=128))
    student = StrongholdPolicyNet(config=STUDENT_PRESETS[size][0])
    teacher.eval().requires_grad_(False)
    before = copy.deepcopy(teacher.state_dict())
    n = 4
    batch = {
        "cat_ids": torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        "cont_feats": torch.randn(n, NUM_TOKENS, CONT_DIM),
        "valid_mask": torch.ones(n, NUM_TOKENS, dtype=torch.bool),
        "a_type": torch.full((n,), TYPE_BAND, dtype=torch.long),
        "a_src": torch.zeros(n, dtype=torch.long),
        "a_tgt": torch.full((n,), -1, dtype=torch.long),
        "a_opt": torch.full((n,), -1, dtype=torch.long),
        "type_mask": torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool),
        "src_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_src": torch.zeros(n, dtype=torch.bool),
        "band_mask": torch.ones(n, teacher.num_bands, dtype=torch.bool),
        "has_band": torch.ones(n, dtype=torch.bool),
        "tgt_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_tgt": torch.zeros(n, dtype=torch.bool),
        "opt_mask": torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": torch.zeros(n, dtype=torch.bool),
    }
    batch["type_mask"][:, [TYPE_BAND, TYPE_READY]] = True
    label_teacher(teacher, batch, device="cpu", batch_size=2, amp_bf16=False)
    assert all(not v.requires_grad for k, v in batch.items() if k.startswith("ref_"))
    with torch.no_grad():
        initial = distillation_kl(student.evaluate_batch(batch, return_dists=True), batch).mean().item()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    stats = distill_update(student, optimizer, batch, device="cpu", epochs=40 if size == "10k" else 12, batch_size=4,
                           value_coef=0.1, amp_bf16=False)
    with torch.no_grad():
        final = distillation_kl(student.evaluate_batch(batch, return_dists=True), batch).mean().item()
    assert final < initial * 0.5
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert all(torch.equal(v, teacher.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in teacher.parameters())


def test_schedule_starts_with_teacher_then_introduces_student():
    assert student_fraction(20, 20, 180, 0.5) == 0
    assert student_fraction(110, 20, 180, 0.5) == 0.25
    assert student_fraction(200, 20, 180, 0.5) == 0.5
    assert student_fraction(400, 20, 180, 0.5) == 0.5


def test_incomplete_validation_cannot_select_best():
    class FailedPool:
        def evaluate_episodes(self, *args, **kwargs):
            return {"episodes": 19, "sim_errors": 1}
    with pytest.raises(RuntimeError, match="Incomplete"):
        evaluate_student(FailedPool(), None, episodes=20, seed_start=100, device="cpu", amp_bf16=False)


def test_cli_requires_balanced_validation(capsys):
    with pytest.raises(SystemExit) as err:
        main(["--teacher", "missing.pt", "--out-dir", "unused", "--eval-episodes", "21"])
    assert err.value.code == 2
    assert "multiple of 20" in capsys.readouterr().err


def test_loop_transformer_backward_compatibility_gradients_and_validation(tmp_path):
    torch.manual_seed(7)
    legacy_cfg = PolicyConfig(d_model=32, n_heads=4, n_layers=2, dim_ff=64, dropout=0.0)
    legacy_model = StrongholdPolicyNet(config=legacy_cfg)
    assert all(
        not k.startswith(("loop_inject_scale", "loop_step_emb", "loop_norms"))
        for k in legacy_model.state_dict()
    )
    legacy_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "config": {
                "d_model": 32,
                "n_heads": 4,
                "n_layers": 2,
                "dim_ff": 64,
                "dropout": 0.0,
            },
            "state_dict": legacy_model.state_dict(),
            "extra": {"tag": "legacy"},
        },
        legacy_path,
    )
    restored_legacy, extra = load_checkpoint(legacy_path, device="cpu")
    assert restored_legacy.cfg.loop_steps == 1
    assert extra["tag"] == "legacy"
    assert all(torch.equal(v, restored_legacy.state_dict()[k]) for k, v in legacy_model.state_dict().items())

    loop_model = StrongholdPolicyNet(config=STUDENT_PRESETS["0.1m-loop4"][0])
    n = 4
    cat_ids = torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long)
    cont_feats = torch.randn(n, NUM_TOKENS, CONT_DIM)
    valid_mask = torch.ones(n, NUM_TOKENS, dtype=torch.bool)
    type_mask = torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool)
    type_mask[:, [TYPE_BAND, TYPE_READY]] = True
    batch = {
        "cat_ids": cat_ids,
        "cont_feats": cont_feats,
        "valid_mask": valid_mask,
        "a_type": torch.full((n,), TYPE_BAND, dtype=torch.long),
        "a_src": torch.zeros(n, dtype=torch.long),
        "a_tgt": torch.full((n,), -1, dtype=torch.long),
        "a_opt": torch.full((n,), -1, dtype=torch.long),
        "type_mask": type_mask,
        "src_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_src": torch.zeros(n, dtype=torch.bool),
        "band_mask": torch.ones(n, loop_model.num_bands, dtype=torch.bool),
        "has_band": torch.ones(n, dtype=torch.bool),
        "tgt_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_tgt": torch.zeros(n, dtype=torch.bool),
        "opt_mask": torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": torch.zeros(n, dtype=torch.bool),
    }
    out = loop_model.evaluate_batch(batch, return_dists=True)
    loss = out["bc_loss"].mean() + 0.1 * (out["value"] ** 2).mean()
    loss.backward()
    assert loop_model.loop_inject_scale is not None and loop_model.loop_inject_scale.grad is not None
    assert torch.isfinite(loop_model.loop_inject_scale.grad).all()
    assert (loop_model.loop_inject_scale.grad.abs().sum(dim=-1) > 0).all()
    assert loop_model.loop_step_emb is not None and loop_model.loop_step_emb.weight.grad is not None
    assert (loop_model.loop_step_emb.weight.grad.abs().sum(dim=-1) > 0).all()
    assert loop_model.loop_norms is not None
    for norm in loop_model.loop_norms:
        assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()
        assert norm.weight.grad.abs().sum().item() > 0.0
        assert norm.bias.grad is not None and torch.isfinite(norm.bias.grad).all()
        assert norm.bias.grad.abs().sum().item() > 0.0

    tm_bytes = type_mask[0].numpy().tobytes()
    specs = [
        ActionMaskSpec(
            type_mask_bytes=tm_bytes,
            src_keys={TYPE_BAND: [0, 1, 2]},
            tgt_keys={},
            opt_bits={},
            num_bands=loop_model.num_bands,
        )
        for _ in range(n)
    ]
    act_out = loop_model.act_batch_tensors(cat_ids, cont_feats, valid_mask, specs, deterministic=True, device="cpu")
    assert len(act_out["a_type"]) == n
    assert all(math.isfinite(v) for v in act_out["log_prob"] + act_out["value"])

    mid_cfg = PolicyConfig(
        d_model=32, n_heads=4, n_layers=3, dim_ff=64,
        loop_steps=4, loop_mode="middle", loop_input_inject=True, loop_step_emb=True, loop_norm=True,
    )
    mid_model = StrongholdPolicyNet(config=mid_cfg)
    mid_out = mid_model.evaluate_batch(batch)
    assert torch.isfinite(mid_out["bc_loss"]).all() and torch.isfinite(mid_out["value"]).all()

    loop_model.eval()
    with torch.no_grad():
        base_out = loop_model.evaluate_batch(batch, return_dists=True)
        loop_model.active_loop_steps = 4
        full_out = loop_model.evaluate_batch(batch, return_dists=True)
        assert torch.equal(base_out["dist_type"], full_out["dist_type"])
        assert torch.equal(base_out["value"], full_out["value"])
        early_outputs = {}
        for k in (1, 2, 3):
            loop_model.active_loop_steps = k
            early_out = loop_model.evaluate_batch(batch, return_dists=True)
            assert torch.isfinite(early_out["bc_loss"]).all() and torch.isfinite(early_out["value"]).all()
            early_outputs[k] = early_out
        assert not torch.allclose(early_outputs[1]["dist_type"], full_out["dist_type"])
        for bad_k in (0, 5):
            loop_model.active_loop_steps = bad_k
            with pytest.raises(ValueError, match="active_loop_steps"):
                loop_model.evaluate_batch(batch)
        loop_model.active_loop_steps = None

    for bad_cfg in (
        PolicyConfig(d_model=32, n_heads=4, n_layers=2, dim_ff=64, loop_steps=0),
        PolicyConfig(d_model=32, n_heads=4, n_layers=2, dim_ff=64, loop_steps=2, loop_mode="bad"),
        PolicyConfig(d_model=32, n_heads=4, n_layers=2, dim_ff=64, loop_steps=4, loop_mode="middle"),
        PolicyConfig(d_model=32, n_heads=4, n_layers=2, dim_ff=64, loop_steps=1, loop_norm=True),
    ):
        with pytest.raises(ValueError):
            StrongholdPolicyNet(config=bad_cfg)


def test_lr_schedule_with_and_without_warmup(capsys):
    assert scheduled_lr(1, 400, 3e-4, 3e-5, warmup_updates=0) == pytest.approx(3e-4)
    assert scheduled_lr(400, 400, 3e-4, 3e-5, warmup_updates=0) == pytest.approx(3e-5)
    assert scheduled_lr(10, 400, 3e-4, 3e-5, warmup_updates=0) > scheduled_lr(200, 400, 3e-4, 3e-5, warmup_updates=0)

    assert scheduled_lr(1, 400, 3e-4, 3e-5, warmup_updates=10) == pytest.approx(5.7e-5)
    assert scheduled_lr(10, 400, 3e-4, 3e-5, warmup_updates=10) == pytest.approx(3e-4)
    assert scheduled_lr(11, 400, 3e-4, 3e-5, warmup_updates=10) < 3e-4
    assert scheduled_lr(400, 400, 3e-4, 3e-5, warmup_updates=10) == pytest.approx(3e-5)

    with pytest.raises(SystemExit) as err:
        main(["--teacher", "missing.pt", "--out-dir", "unused", "--lr-warmup-updates", "-1"])
    assert err.value.code == 2
    assert "non-negative" in capsys.readouterr().err
