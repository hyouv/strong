"""Tests for CUDA bfloat16 AMP support and d384 L8 (14M) launcher defaults."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import torch

from stronghold_rl.bc import BCDataset, save_checkpoint, train_bc
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import (
    CONT_DIM,
    NUM_ACTION_TYPES,
    NUM_CAT_FIELDS,
    NUM_SUB_OPTS,
    NUM_TOKENS,
    TYPE_BAND,
    TYPE_READY,
)
from stronghold_rl.model import (
    PolicyConfig,
    StrongholdPolicyNet,
    _masked_log_softmax_and_entropy,
    _sample_batch_masked,
    amp_autocast,
    resolve_amp_dtype,
)
from stronghold_rl.ppo import PPOConfig, build_ppo_optimizer, main as ppo_main, ppo_update


def test_resolve_amp_dtype_and_fp32_head_stability() -> None:
    """CPU falls back cleanly to None; bf16 logits always yield exact fp32 log_probs/entropy/samples."""
    assert resolve_amp_dtype("cpu", False) is None
    assert resolve_amp_dtype("cpu", True) is None
    with amp_autocast("cpu", True):
        x = torch.randn(4, 8)
        assert x.dtype == torch.float32

    logits_bf16 = torch.tensor([[1.5, -0.5, 0.2, 2.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)
    mask = torch.tensor([[True, False, True, True], [False, False, False, False]])
    active = torch.tensor([True, False])

    lp, ent = _masked_log_softmax_and_entropy(logits_bf16, mask, active=active)
    assert lp.dtype == torch.float32 and ent.dtype == torch.float32
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()
    assert float(ent[1]) == 0.0
    assert abs(float(lp[0, [0, 2, 3]].exp().sum()) - 1.0) < 1e-5

    idx, chosen_lp, s_ent = _sample_batch_masked(logits_bf16, mask, active=active, deterministic=True)
    assert int(idx[0]) == 3
    assert chosen_lp.dtype == torch.float32 and s_ent.dtype == torch.float32
    assert float(chosen_lp[1]) == 0.0


def test_d384_l8_param_count_and_bc_ppo_amp_flag_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """d384 L8 ff1024 builds ~14.06M params and --amp-bf16 runs cleanly through BC and PPO."""
    cat = get_catalog()
    cfg_14m = PolicyConfig(d_model=384, n_heads=8, n_layers=8, dim_ff=1024, dropout=0.0)
    m_14m = StrongholdPolicyNet(catalog=cat, config=cfg_14m)
    n_params = sum(p.numel() for p in m_14m.parameters())
    assert 13_500_000 < n_params < 14_600_000

    # Small model BC + PPO smoke with amp_bf16=True (graceful fallback on CPU, real bf16 on CUDA)
    torch.manual_seed(3848)
    small = StrongholdPolicyNet(catalog=cat, config=PolicyConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64))
    n = 8
    opening = torch.arange(n) < 2
    types = torch.where(opening, TYPE_BAND, TYPE_READY)
    tm = torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool)
    tm[torch.arange(n), types] = True
    bm = opening[:, None].expand(n, small.num_bands).clone()
    ds = BCDataset(
        cat_ids=torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        cont_feats=torch.randn(n, NUM_TOKENS, CONT_DIM),
        valid_mask=(torch.arange(NUM_TOKENS) < 4).expand(n, NUM_TOKENS).clone(),
        a_type=types,
        a_src=torch.where(opening, 0, -1),
        a_tgt=torch.full((n,), -1, dtype=torch.long),
        a_opt=torch.full((n,), -1, dtype=torch.long),
        type_mask=tm,
        src_mask=torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        has_src=torch.zeros(n, dtype=torch.bool),
        band_mask=bm,
        has_band=opening,
        tgt_mask=torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        has_tgt=torch.zeros(n, dtype=torch.bool),
        opt_mask=torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        has_opt=torch.zeros(n, dtype=torch.bool),
        returns=torch.linspace(-1.0, 1.0, n),
    )
    # Dataset caches with auxiliary _metadata dicts must load cleanly
    ds_meta_path = tmp_path / "ds_with_meta.pt"
    torch.save({**ds.__dict__, "_metadata": {"schema_version": 2, "opening_policy": "balanced-v1"}}, ds_meta_path)
    ds_loaded = BCDataset.load(ds_meta_path)
    assert len(ds_loaded) == n
    hist = train_bc(small, ds_loaded, epochs=1, batch_size=4, device="cpu", amp_bf16=True, verbose=False)
    assert len(hist) == 1 and torch.isfinite(torch.tensor(hist[0]["loss"]))

    init_ckpt = tmp_path / "small_init.pt"
    out_ckpt = tmp_path / "small_out.pt"
    save_checkpoint(small, init_ckpt)
    ppo_main(
        [
            "--modes", "mode_single_5",
            "--init-ckpt", str(init_ckpt),
            "--updates", "1",
            "--critic-warmup", "0",
            "--episodes-per-update", "1",
            "--workers", "1",
            "--sync-rollout",
            "--ppo-epochs", "1",
            "--minibatch-size", "32",
            "--kl-coef", "0.0",
            "--amp-bf16",
            "--eval-episodes", "0",
            "--save-every", "0",
            "--device", "cpu",
            "--seed", "89100",
            "--out", str(out_ckpt),
        ]
    )
    out_text = capsys.readouterr().out
    assert out_ckpt.exists()
    assert "amp=" in out_text


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    reason="CUDA bfloat16 GPU required",
)
def test_cuda_bf16_logprob_parity_and_ppo_update_14m() -> None:
    """On bf16-capable CUDA GPU, rollout vs evaluate_batch log-probs match closely and 14M ppo_update stays finite."""
    device = torch.device("cuda:0")
    cat = get_catalog()
    torch.manual_seed(1406)
    model = StrongholdPolicyNet(
        catalog=cat,
        config=PolicyConfig(d_model=384, n_heads=8, n_layers=8, dim_ff=1024, dropout=0.0),
    ).to(device)
    model.eval()

    n = 16
    opening = torch.arange(n) < 4
    types = torch.where(opening, TYPE_BAND, TYPE_READY)
    tm = torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool)
    tm[torch.arange(n), types] = True
    bm = opening[:, None].expand(n, model.num_bands).clone()
    batch = {
        "cat_ids": torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        "cont_feats": torch.randn(n, NUM_TOKENS, CONT_DIM),
        "valid_mask": (torch.arange(NUM_TOKENS) < 32).expand(n, NUM_TOKENS).clone(),
        "a_type": types,
        "a_src": torch.where(opening, 0, -1),
        "a_tgt": torch.full((n,), -1, dtype=torch.long),
        "a_opt": torch.full((n,), -1, dtype=torch.long),
        "type_mask": tm,
        "src_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_src": torch.zeros(n, dtype=torch.bool),
        "band_mask": bm,
        "has_band": opening,
        "tgt_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_tgt": torch.zeros(n, dtype=torch.bool),
        "opt_mask": torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": torch.zeros(n, dtype=torch.bool),
        "is_strategic": opening,
        "advantages": torch.linspace(-1.0, 1.0, n),
        "returns": torch.linspace(-1.0, 1.0, n),
    }
    mb_dev = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad(), amp_autocast(device, True):
        eval_out = model.evaluate_batch(mb_dev)
    assert eval_out["log_prob"].dtype == torch.float32
    assert eval_out["value"].dtype == torch.float32
    assert eval_out["entropy"].dtype == torch.float32

    batch["old_log_prob"] = eval_out["log_prob"].detach().cpu()
    batch["ref_log_prob"] = eval_out["log_prob"].detach().cpu()
    batch["values"] = eval_out["value"].detach().cpu()

    opt = build_ppo_optimizer(model, lr=2e-5, critic_lr=8e-5)
    stats = ppo_update(
        model,
        opt,
        batch,
        cfg=PPOConfig(
            ppo_epochs=1,
            minibatch_size=8,
            kl_coef=0.01,
            band_diversity_coef=0.001,
            amp_bf16=True,
            target_kl=0.0,
        ),
        device=device,
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert stats["approx_kl"] < 0.05


@pytest.mark.parametrize("amp_flag", ["1", "0"])
def test_launcher_scripts_emit_d384_l8_and_bf16_flags(tmp_path: Path, amp_flag: str) -> None:
    """Both launchers default to d384 L8 ff1024 and cleanly toggle --amp-bf16 without set -u errors."""
    root = Path(__file__).resolve().parents[1]

    # 1. Cold launcher DRY_RUN
    env_cold = dict(os.environ, DRY_RUN="1", RUN_ID="scale14m_test", ROOT_DIR=str(root), AMP_BF16=amp_flag)
    for k in ("D_MODEL", "N_HEADS", "N_LAYERS", "DIM_FF"):
        env_cold.pop(k, None)
    res_cold = subprocess.run(
        ["bash", str(root / "scripts/train_server_5m_v2_cold.sh"), "easy"],
        env=env_cold, text=True, capture_output=True, check=True,
    )
    assert "d=384, heads=8, layers=8, ff=1024" in res_cold.stdout
    cmd_line = next(line for line in res_cold.stdout.splitlines() if "stronghold_rl.ppo" in line)
    cold_args = shlex.split(cmd_line)
    assert ("--amp-bf16" in cold_args) == (amp_flag == "1")

    # 2. v2 launcher full `all` (bc -> normal -> hard -> abyss) with mock python
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if args[0] == '-c': sys.exit(0)\n"
        "with open(os.environ['CAPTURE_FILE'], 'a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "for flag in ('--out', '--best-out'):\n"
        "    if flag in args:\n"
        "        p = pathlib.Path(args[args.index(flag) + 1])\n"
        "        p.parent.mkdir(parents=True, exist_ok=True)\n"
        "        p.touch()\n"
    )
    fake_python.chmod(0o755)
    capture = tmp_path / "cmds_all.jsonl"
    env_v2 = dict(
        os.environ,
        ROOT_DIR=str(tmp_path),
        PYTHON_BIN=str(fake_python),
        CAPTURE_FILE=str(capture),
        LOG_FILE=str(tmp_path / "train_all.log"),
        AMP_BF16=amp_flag,
    )
    for k in ("D_MODEL", "N_HEADS", "N_LAYERS", "DIM_FF", "BC_LR", "BC_CKPT", "NORMAL_CKPT", "HARD_CKPT", "ABYSS_CKPT"):
        env_v2.pop(k, None)
    subprocess.run(
        ["bash", str(root / "scripts/train_server_5m_v2.sh"), "all"],
        env=env_v2, text=True, capture_output=True, check=True,
    )
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(calls) == 4  # bc, normal, hard, abyss
    bc_call = calls[0]
    assert bc_call[bc_call.index("--d-model") + 1] == "384"
    assert bc_call[bc_call.index("--n-heads") + 1] == "8"
    assert bc_call[bc_call.index("--n-layers") + 1] == "8"
    assert bc_call[bc_call.index("--dim-ff") + 1] == "1024"
    assert bc_call[bc_call.index("--lr") + 1] == "6e-4"
    assert "v2feat_bc_14m_" in bc_call[bc_call.index("--out") + 1]
    assert "v2feat_solo_1_8_" in bc_call[bc_call.index("--dataset-cache") + 1]
    for call in calls:
        assert ("--amp-bf16" in call) == (amp_flag == "1")
