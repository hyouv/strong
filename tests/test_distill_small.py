"""Different-size teacher/student training and compression contract."""
import copy

import pytest
import torch

from stronghold_rl.bc import load_checkpoint, save_checkpoint
from stronghold_rl.codec import CONT_DIM, NUM_ACTION_TYPES, NUM_CAT_FIELDS, NUM_SUB_OPTS, NUM_TOKENS, TYPE_BAND, TYPE_READY
from stronghold_rl.distill_small import (
    STUDENT_CONFIG, STUDENT_PRESETS, distill_update, evaluate_student, label_teacher, main, student_fraction,
)
from stronghold_rl.model import PolicyConfig, StrongholdPolicyNet
from stronghold_rl.ppo import distillation_kl


@pytest.mark.parametrize("size,expected", [("1m", 996781), ("0.1m", 99325), ("10k", 9889)])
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


@pytest.mark.parametrize("size", ["0.1m", "10k"])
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
