"""Boss-routed policy distillation tests using tiny CPU models."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from stronghold_rl.codec import (
    CONT_DIM,
    NUM_ACTION_TYPES,
    NUM_CAT_FIELDS,
    NUM_SUB_OPTS,
    NUM_TOKENS,
    TYPE_BAND,
    TYPE_READY,
)
from stronghold_rl.model import PolicyConfig, StrongholdPolicyNet
from stronghold_rl.ppo import (
    DISTILL_HEADS,
    PPOConfig,
    _compute_reference_policy,
    _finalize_ppo_batch,
    distillation_kl,
    main as ppo_main,
    ppo_update,
)
from stronghold_rl.rollout import active_boss_id


def _small_model(seed: int = 1701) -> StrongholdPolicyNet:
    torch.manual_seed(seed)
    return StrongholdPolicyNet(config=PolicyConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64, dropout=0.0))


def _base_batch(model: StrongholdPolicyNet, n: int = 4) -> dict[str, torch.Tensor]:
    type_mask = torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool)
    type_mask[:, TYPE_READY] = True
    type_mask[:, TYPE_BAND] = True
    return {
        "cat_ids": torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        "cont_feats": torch.zeros(n, NUM_TOKENS, CONT_DIM),
        "valid_mask": torch.ones(n, NUM_TOKENS, dtype=torch.bool),
        "a_type": torch.full((n,), TYPE_READY, dtype=torch.long),
        "a_src": torch.full((n,), -1, dtype=torch.long),
        "a_tgt": torch.full((n,), -1, dtype=torch.long),
        "a_opt": torch.full((n,), -1, dtype=torch.long),
        "type_mask": type_mask,
        "src_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_src": torch.zeros(n, dtype=torch.bool),
        "band_mask": torch.zeros(n, model.num_bands, dtype=torch.bool),
        "has_band": torch.zeros(n, dtype=torch.bool),
        "tgt_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_tgt": torch.zeros(n, dtype=torch.bool),
        "opt_mask": torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": torch.zeros(n, dtype=torch.bool),
    }


def _reference_pair() -> tuple[StrongholdPolicyNet, StrongholdPolicyNet]:
    reference = _small_model()
    teacher = copy.deepcopy(reference)
    with torch.no_grad():
        teacher.type_head[-1].bias[TYPE_READY] += 2.0
        teacher.type_head[-1].bias[TYPE_BAND] -= 1.0
    reference.eval()
    teacher.eval()
    return reference, teacher


def _episodes(
    model: StrongholdPolicyNet, bosses: list[str]
) -> list[list[dict]]:
    batch = _base_batch(model, len(bosses))
    with torch.no_grad():
        out = model.evaluate_batch(batch)
    episodes = []
    for i, boss in enumerate(bosses):
        transition = {
            "cat_ids": batch["cat_ids"][i],
            "cont_feats": batch["cont_feats"][i],
            "valid_mask": batch["valid_mask"][i],
            "a_type": int(batch["a_type"][i]),
            "a_src": -1,
            "a_tgt": -1,
            "a_opt": -1,
            "old_log_prob": float(out["log_prob"][i]),
            "value": float(out["value"][i]),
            "reward": 1.0 if i % 2 == 0 else -1.0,
            "done": True,
            "round_end": True,
            "is_strategic": False,
            "boss_id": boss,
        }
        for key in ("type_mask", "src_mask", "band_mask", "tgt_mask", "opt_mask"):
            transition[key] = batch[key][i]
        for key in ("has_src", "has_band", "has_tgt", "has_opt"):
            transition[key] = bool(batch[key][i])
        episodes.append([transition])
    return episodes


def _log_distribution(probs: list[float], mask: torch.Tensor) -> torch.Tensor:
    p = torch.tensor(probs, dtype=torch.float32).unsqueeze(0)
    return p.clamp_min(1e-30).log().masked_fill(~mask, -1e9)


def test_distillation_kl_is_zero_for_identical_distributions() -> None:
    masks = {
        "type_mask": torch.tensor([[True, True, False], [True, False, True]]),
        "src_mask": torch.tensor([[True, True, False], [False, True, True]]),
        "band_mask": torch.tensor([[True, True], [True, False]]),
        "tgt_mask": torch.tensor([[True, False], [True, True]]),
        "opt_mask": torch.tensor([[True, True, False], [False, True, True]]),
    }
    active = {
        "has_src": torch.tensor([True, False]),
        "has_band": torch.tensor([False, True]),
        "has_tgt": torch.tensor([True, False]),
        "has_opt": torch.tensor([False, True]),
    }
    student_out = {}
    mb = {**masks, **active}
    for dist_key, mask_key, _ in DISTILL_HEADS:
        mask = masks[mask_key]
        probs = mask.float() / mask.sum(dim=1, keepdim=True)
        lp = probs.clamp_min(1e-30).log().masked_fill(~mask, -1e9)
        student_out[dist_key] = lp.clone().requires_grad_(True)
        mb["ref_" + dist_key] = lp.clone()
    kl = distillation_kl(student_out, mb)
    assert torch.allclose(kl, torch.zeros(2), atol=1e-7)


def test_distillation_kl_matches_manual_forward_kl_and_ignores_invalid_or_inactive_terms() -> None:
    specs = {
        "type": ([0.6, 0.4, 0.0], [0.5, 0.5, 0.0], [True, True, True], None),
        "src": ([0.2, 0.3, 0.5, 0.0], [0.7, 0.2, 0.1, 0.0], [True, True, True, True], "has_src"),
        "band": ([0.9, 0.1], [0.1, 0.9], [True, True], "has_band"),
        "tgt": ([0.8, 0.2], [0.3, 0.7], [True, True], "has_tgt"),
        "opt": ([0.25, 0.75, 0.0], [0.5, 0.5, 0.0], [True, True, False], "has_opt"),
    }
    active = {"has_src": torch.tensor([True]), "has_band": torch.tensor([False]),
              "has_tgt": torch.tensor([False]), "has_opt": torch.tensor([True])}
    student_out = {}
    mb = dict(active)
    expected = torch.zeros(1)
    for name, (ref_probs, student_probs, legal, active_key) in specs.items():
        mask = torch.tensor([legal])
        ref_lp = _log_distribution(ref_probs, mask)
        student_lp = _log_distribution(student_probs, mask)
        if name == "type":
            student_lp[0, 2] = -123.0
        student_out["dist_" + name] = student_lp
        mb["ref_dist_" + name] = ref_lp
        mb[name + "_mask"] = mask
        if active_key is None or bool(active[active_key][0]):
            p = torch.tensor(ref_probs)
            q = torch.tensor(student_probs)
            expected += (p * (p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log())).sum()
    actual = distillation_kl(student_out, mb)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_compute_reference_policy_routes_each_row_to_teacher_or_self() -> None:
    reference, teacher = _reference_pair()
    batch = _base_batch(reference, 3)
    is_teacher = torch.tensor([True, False, True])
    ref_lp, ref_dists = _compute_reference_policy(reference, teacher, is_teacher, batch, chunk_size=2)
    for i in range(3):
        model = teacher if is_teacher[i] else reference
        row = {k: v[i : i + 1] for k, v in batch.items()}
        with torch.no_grad():
            expected = model.evaluate_batch(row, return_dists=True)
        assert torch.allclose(ref_lp[i : i + 1], expected["log_prob"], atol=1e-6)
        for dist_key, _, _ in DISTILL_HEADS:
            assert torch.allclose(ref_dists["ref_" + dist_key][i : i + 1], expected[dist_key], atol=1e-6)
    assert not torch.allclose(ref_dists["ref_dist_type"][0], ref_dists["ref_dist_type"][1])


def test_finalize_batch_adds_distillation_references_only_when_enabled() -> None:
    reference, teacher = _reference_pair()
    episodes = _episodes(reference, ["boss_17", "boss_4", "boss_17", "boss_9"])
    cfg = PPOConfig(distill_coef=1.0, distill_teacher_boss="boss_17", kl_coef=0.025)
    batch, n = _finalize_ppo_batch(episodes, cfg=cfg, ref_model=reference, teacher_model=teacher, device="cpu")
    assert n == 4
    assert batch["is_teacher"].tolist() == [True, False, True, False]
    assert all("ref_" + dist_key in batch for dist_key, _, _ in DISTILL_HEADS)

    plain_cfg = PPOConfig(kl_coef=0.0)
    plain, _ = _finalize_ppo_batch(episodes, cfg=plain_cfg, ref_model=None, device="cpu")
    disabled, _ = _finalize_ppo_batch(
        episodes, cfg=plain_cfg, ref_model=reference, teacher_model=teacher, device="cpu"
    )
    assert set(disabled) == set(plain)
    assert "is_teacher" not in disabled
    assert not any(key.startswith("ref_dist_") for key in disabled)


def test_ppo_update_with_distillation_is_finite_and_backpropagates() -> None:
    reference, teacher = _reference_pair()
    student = copy.deepcopy(reference)
    episodes = _episodes(reference, ["boss_17", "boss_4", "boss_17", "boss_9"])
    cfg = PPOConfig(
        distill_coef=0.5,
        distill_self_coef=0.25,
        distill_teacher_boss="boss_17",
        ppo_epochs=1,
        minibatch_size=4,
        kl_coef=0.0,
        ent_coef=0.0,
        target_kl=0.0,
    )
    rollout, _ = _finalize_ppo_batch(episodes, cfg=cfg, ref_model=reference, teacher_model=teacher, device="cpu")
    before = student.type_head[-1].bias.detach().clone()
    stats = ppo_update(student, torch.optim.SGD(student.parameters(), lr=0.01), rollout, cfg=cfg)
    assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())
    assert stats["distill_kl_teacher"] > 0.0
    assert abs(stats["distill_kl_self"]) < 1e-6
    assert not torch.equal(student.type_head[-1].bias, before)
    grads = [p.grad for p in student.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad) for grad in grads)


def test_active_boss_id_switches_only_when_hidden_round_starts() -> None:
    frame = {"pub": {"round": 14, "hiddenRound": 15, "bossId": "boss_17", "hiddenBossId": "boss_3"}}
    assert active_boss_id(frame) == "boss_17"
    frame["pub"]["round"] = 15
    assert active_boss_id(frame) == "boss_3"
    frame["pub"]["hiddenRound"] = None
    assert active_boss_id(frame) == "boss_17"


def test_cli_rejects_distillation_without_teacher(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        ppo_main(["--distill-coef", "1.0", "--init-ckpt", "model.pt"])
    assert exc.value.code == 2
    assert "--distill-coef > 0 requires --teacher-ckpt" in capsys.readouterr().err


def test_distill_launcher_preserves_recipe_handoffs_and_eval_ckpt(tmp_path: Path) -> None:
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/v2feat_cold_trial_continuation.env").write_text("exit 91\n")
    original = tmp_path / "original.pt"
    teacher = tmp_path / "teacher.pt"
    original.touch()
    teacher.touch()
    fake = tmp_path / "python"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json,os,pathlib,sys\n"
        "args=sys.argv[1:]\n"
        'if args[0]=="-c":sys.exit(0)\n'
        'with open(os.environ["CAPTURE_FILE"],"a") as f:f.write(json.dumps(args)+"\\n")\n'
        'for flag in ("--out","--best-out"):\n'
        " if flag in args:\n"
        "  p=pathlib.Path(args[args.index(flag)+1]);p.parent.mkdir(parents=True,exist_ok=True);p.touch()\n"
    )
    fake.chmod(0o755)
    capture = tmp_path / "calls.jsonl"
    script = Path(__file__).resolve().parents[1] / "scripts/train_distill.sh"
    env = dict(
        os.environ,
        ROOT_DIR=str(tmp_path),
        RUN_ID="trial",
        INIT_CKPT=str(original),
        TEACHER_CKPT=str(teacher),
        PYTHON_BIN=str(fake),
        CAPTURE_FILE=str(capture),
        ABYSS_BOSS_WEIGHTS="",
        ABYSS_EVAL_BOSS_WEIGHTS="",
    )
    subprocess.run(["bash", str(script), "all"], env=env, check=True, capture_output=True, text=True, encoding="utf-8")
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(calls) == 2
    arg = lambda call, key: call[call.index(key) + 1]
    assert [arg(call, "--modes") for call in calls] == ["tier3", "tier4"]
    assert [arg(call, "--mix-modes") for call in calls] == ["1-8", "1-14"]
    assert [arg(call, "--init-ckpt") for call in calls] == [
        str(original), "checkpoints/distill_trial_hard_best.pt"
    ]
    assert [arg(call, "--updates") for call in calls] == ["240", "500"]
    assert all(arg(call, "--teacher-ckpt") == str(teacher) for call in calls)
    assert all(arg(call, "--teacher-boss") == "boss_17" for call in calls)
    assert all(arg(call, "--distill-coef") == "1.0" for call in calls)
    assert arg(calls[1], "--boss-weights") == ""
    assert arg(calls[1], "--eval-boss-weights") == ""

    subprocess.run(
        ["bash", str(script), "eval_hard", "explicit.pt"], env=env, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    eval_call = json.loads(capture.read_text().splitlines()[-1])
    assert eval_call[eval_call.index("--eval-only") + 1] == "explicit.pt"
