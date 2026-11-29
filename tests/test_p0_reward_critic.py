"""Tests for P0 reward normalization, opening MC credit, and decoupled Critic LR."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
import torch

from stronghold_rl.bc import save_checkpoint
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import (
    CONT_DIM,
    NUM_ACTION_TYPES,
    NUM_CAT_FIELDS,
    NUM_SUB_OPTS,
    NUM_TOKENS,
    TYPE_BAND,
    TYPE_BOND_GROUP,
    TYPE_INFO_READY,
    TYPE_READY,
)
from stronghold_rl.model import PolicyConfig, StrongholdPolicyNet
from stronghold_rl.ppo import (
    PPOConfig,
    _finalize_ppo_batch,
    build_ppo_optimizer,
    collect_ppo_rollouts,
    compute_critic_ppo_lr,
    main as ppo_main,
    ppo_update,
    set_ppo_optimizer_lrs,
)
from stronghold_rl.rollout import AsyncActorPool


def _dummy_transition(
    *,
    a_type: int,
    reward: float = 0.0,
    value: float = 0.0,
    done: bool = False,
    round_end: bool = False,
    num_bands: int = 8,
) -> dict:
    tm = torch.zeros(NUM_ACTION_TYPES, dtype=torch.bool)
    tm[a_type] = True
    return {
        "cat_ids": torch.zeros(NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        "cont_feats": torch.zeros(NUM_TOKENS, CONT_DIM, dtype=torch.float32),
        "valid_mask": torch.ones(NUM_TOKENS, dtype=torch.bool),
        "a_type": a_type,
        "a_src": 0 if a_type in (TYPE_BAND, TYPE_BOND_GROUP) else -1,
        "a_tgt": -1,
        "a_opt": -1,
        "type_mask": tm,
        "src_mask": torch.zeros(NUM_TOKENS, dtype=torch.bool),
        "has_src": False,
        "band_mask": torch.ones(num_bands, dtype=torch.bool),
        "has_band": a_type == TYPE_BAND,
        "tgt_mask": torch.zeros(NUM_TOKENS, dtype=torch.bool),
        "has_tgt": False,
        "opt_mask": torch.zeros(NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": False,
        "old_log_prob": -0.5,
        "value": value,
        "reward": reward,
        "done": done,
        "round_end": round_end,
        "is_strategic": a_type in (TYPE_BOND_GROUP, TYPE_BAND),
    }


def _make_two_round_episode(*, terminal_reward: float, open_val: float, prep_val: float, prep_steps: int = 20) -> list[dict]:
    ep: list[dict] = [
        _dummy_transition(a_type=TYPE_BOND_GROUP, reward=0.0, value=open_val),
        _dummy_transition(a_type=TYPE_INFO_READY, reward=0.0, value=open_val),
        _dummy_transition(a_type=TYPE_BAND, reward=0.0, value=open_val),
        _dummy_transition(a_type=TYPE_INFO_READY, reward=0.04, value=open_val, round_end=True),
    ]
    for s in range(prep_steps):
        is_end = s == prep_steps - 1
        ep.append(
            _dummy_transition(
                a_type=TYPE_READY,
                reward=-0.0005 + (0.04 if is_end else 0.0),
                value=prep_val,
                round_end=is_end,
            )
        )
    for s in range(prep_steps):
        is_end = s == prep_steps - 1
        ep.append(
            _dummy_transition(
                a_type=TYPE_READY,
                reward=-0.0005 + (terminal_reward if is_end else 0.0),
                value=prep_val,
                done=is_end,
                round_end=is_end,
            )
        )
    return ep


def test_opening_mc_adv_exact_return_and_group_standardization() -> None:
    """Opening steps must get exact round-discounted MC returns/advantages normalized separately from PREP."""
    prep_steps = 20
    ep_win = _make_two_round_episode(terminal_reward=1.5, open_val=0.4, prep_val=0.2, prep_steps=prep_steps)
    ep_loss = _make_two_round_episode(terminal_reward=-1.5, open_val=0.4, prep_val=0.2, prep_steps=prep_steps)
    cfg = PPOConfig(
        gamma_intra=1.0,
        gamma_round=0.97,
        gae_lambda=0.95,
        gae_lambda_intra=0.95,
        opening_mc_adv=True,
        kl_coef=0.0,
    )
    batch, n_trans = _finalize_ppo_batch([ep_win, ep_loss], cfg=cfg, ref_model=None, device="cpu")
    assert n_trans == len(ep_win) + len(ep_loss)
    assert "values" in batch and batch["values"].shape == (n_trans,)

    # Analytical round-discounted MC returns at Round 0 (before step-3 round_end):
    # r0->1 = 0.04, r1 = -0.0005*20 + 0.04 = 0.03, r2 = -0.0005*20 +/- 1.5
    r1 = -0.0005 * prep_steps + 0.04
    r2_win = -0.0005 * prep_steps + 1.5
    r2_loss = -0.0005 * prep_steps - 1.5
    expected_mc_win = 0.04 + 0.97 * (r1 + 0.97 * r2_win)
    expected_mc_loss = 0.04 + 0.97 * (r1 + 0.97 * r2_loss)

    ep_len = len(ep_win)
    # Both BOND_GROUP (idx 0) and BAND (idx 2) receive unattenuated exact MC return
    assert abs(float(batch["returns"][0]) - expected_mc_win) < 1e-5
    assert abs(float(batch["returns"][2]) - expected_mc_win) < 1e-5
    assert abs(float(batch["returns"][ep_len + 0]) - expected_mc_loss) < 1e-5
    assert abs(float(batch["returns"][ep_len + 2]) - expected_mc_loss) < 1e-5

    # Compare against opening_mc_adv=False: PREP returns must be identical, while opening returns were heavily decayed
    cfg_no_mc = PPOConfig(
        gamma_intra=1.0,
        gamma_round=0.97,
        gae_lambda=0.95,
        gae_lambda_intra=0.95,
        opening_mc_adv=False,
        kl_coef=0.0,
    )
    batch_no_mc, _ = _finalize_ppo_batch([ep_win, ep_loss], cfg=cfg_no_mc, ref_model=None, device="cpu")
    prep_idx = 4
    assert abs(float(batch["returns"][prep_idx]) - float(batch_no_mc["returns"][prep_idx])) < 1e-6
    assert abs(float(batch["returns"][2]) - float(batch["returns"][ep_len + 2])) > 2.5
    assert abs(float(batch_no_mc["returns"][2]) - float(batch_no_mc["returns"][ep_len + 2])) < 0.8

    # Separate standardization: both opening and non-opening groups have ~0 mean and ~1 std
    open_mask = (batch["a_type"] == TYPE_BOND_GROUP) | (batch["a_type"] == TYPE_BAND)
    open_adv = batch["advantages"][open_mask]
    other_adv = batch["advantages"][~open_mask]
    assert abs(float(open_adv.mean())) < 1e-5
    assert abs(float(open_adv.std()) - 1.0) < 1e-4
    assert abs(float(other_adv.mean())) < 1e-5
    assert abs(float(other_adv.std()) - 1.0) < 1e-4
    assert float(batch["advantages"][2]) > 0.5
    assert float(batch["advantages"][ep_len + 2]) < -0.5

    # Degenerate zero-variance opening advantages stay finite and zeroed
    batch_same, _ = _finalize_ppo_batch([ep_win, ep_win], cfg=cfg, ref_model=None, device="cpu")
    same_open_adv = batch_same["advantages"][open_mask]
    assert torch.isfinite(batch_same["advantages"]).all()
    assert torch.allclose(same_open_adv, torch.zeros_like(same_open_adv), atol=1e-6)


def test_opening_mc_adv_fallback_with_single_opening() -> None:
    """When fewer than 2 opening steps exist, standardization falls back cleanly to global."""
    ep = [
        _dummy_transition(a_type=TYPE_BAND, reward=0.0, value=0.1, round_end=True),
        _dummy_transition(a_type=TYPE_READY, reward=1.0, value=0.2, done=True),
    ]
    cfg = PPOConfig(gamma_intra=1.0, gamma_round=0.97, opening_mc_adv=True, kl_coef=0.0)
    batch, _ = _finalize_ppo_batch([ep], cfg=cfg, ref_model=None, device="cpu")
    assert torch.isfinite(batch["advantages"]).all()
    assert abs(float(batch["advantages"].mean())) < 1e-5


def _make_forced_band_ready_model(cat, band_id: str) -> StrongholdPolicyNet:
    """Tiny deterministic-logit model that always picks `band_id` at BAND_DRAFT and READY in PREP."""
    torch.manual_seed(9101)
    model = StrongholdPolicyNet(catalog=cat, config=PolicyConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64))
    model.eval()
    band_idx = cat.band_to_idx[band_id]
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.band_head[-1].bias[band_idx] = 40.0
        model.type_head[-1].bias[TYPE_BAND] = 40.0
        model.type_head[-1].bias[TYPE_BOND_GROUP] = 40.0
        model.type_head[-1].bias[TYPE_INFO_READY] = 40.0
        model.type_head[-1].bias[TYPE_READY] = 40.0
    return model


def test_lp_loss_fraction_normalizes_by_initial_hp_and_matches_sync_async() -> None:
    """Fraction mode divides LP lost by each band's starting HP (40 vs 26) identically in sync & async pools."""
    cat = get_catalog()
    expected_hp = {"band_sarkazb": 40.0, "band_weakness": 26.0}

    for band_id, init_hp in expected_hp.items():
        model = _make_forced_band_ready_model(cat, band_id)
        base_kwargs = dict(
            gamma=1.0,
            gamma_intra=1.0,
            gamma_round=1.0,
            gae_lambda=1.0,
            gae_lambda_intra=1.0,
            step_penalty=0.0,
            round_survive_bonus=0.0,
            lp_loss_penalty=-1.0,
            victory_reward=0.0,
            defeat_reward=0.0,
            max_prep_steps_per_round=4,
            kl_coef=0.0,
            tier1_ban_bands=(),
        )
        cfg_abs = PPOConfig(lp_loss_mode="absolute", **base_kwargs)
        cfg_frac = PPOConfig(lp_loss_mode="fraction", **base_kwargs)

        torch.manual_seed(42)
        b_abs_sync, _ = collect_ppo_rollouts(
            model, num_episodes=1, modes=("mode_single_5",), seed_start=77001,
            num_workers=1, ppo_cfg=cfg_abs, use_async_pool=False, catalog=cat,
        )
        torch.manual_seed(42)
        b_frac_sync, _ = collect_ppo_rollouts(
            model, num_episodes=1, modes=("mode_single_5",), seed_start=77001,
            num_workers=1, ppo_cfg=cfg_frac, use_async_pool=False, catalog=cat,
        )
        with AsyncActorPool(num_workers=1, min_batch=1) as pool:
            torch.manual_seed(42)
            b_frac_async, _ = collect_ppo_rollouts(
                model, num_episodes=1, modes=("mode_single_5",), seed_start=77001,
                num_workers=1, ppo_cfg=cfg_frac, pool=pool, use_async_pool=True, catalog=cat,
            )

        # With READY-only policy and zero non-LP rewards, step-0 return is exact total LP penalty
        tot_abs = float(b_abs_sync["returns"][0])
        tot_frac_sync = float(b_frac_sync["returns"][0])
        tot_frac_async = float(b_frac_async["returns"][0])
        assert tot_abs < -1.0, f"Expected LP loss in READY-only episode for {band_id}, got {tot_abs}"
        assert abs(tot_abs / tot_frac_sync - init_hp) < 1e-4
        assert abs(tot_frac_sync - tot_frac_async) < 1e-5


def test_critic_lr_schedule_and_disjoint_optimizer_groups() -> None:
    """Critic LR helper enforces mult/floor/cap and build_ppo_optimizer partitions parameters cleanly."""
    # Legacy default matches actor LR exactly
    assert compute_critic_ppo_lr(3e-5, critic_lr_mult=1.0, critic_lr_min=0.0, critic_lr_cap=2e-4) == pytest.approx(3e-5)
    # EASY: 1e-4 -> 2.5e-5 maps to 2e-4 -> 1e-4
    assert compute_critic_ppo_lr(1e-4, critic_lr_mult=4.0, critic_lr_min=3e-5, critic_lr_cap=2e-4) == pytest.approx(2e-4)
    assert compute_critic_ppo_lr(2.5e-5, critic_lr_mult=4.0, critic_lr_min=3e-5, critic_lr_cap=2e-4) == pytest.approx(1e-4)
    # NORMAL/HARD/ABYSS: 2.5e-5 -> 3e-6 maps to 1e-4 -> 3e-5
    assert compute_critic_ppo_lr(2.5e-5, critic_lr_mult=4.0, critic_lr_min=3e-5, critic_lr_cap=2e-4) == pytest.approx(1e-4)
    assert compute_critic_ppo_lr(3e-6, critic_lr_mult=4.0, critic_lr_min=3e-5, critic_lr_cap=2e-4) == pytest.approx(3e-5)
    # Sub-unity multiplier is respected
    assert compute_critic_ppo_lr(1e-4, critic_lr_mult=0.5, critic_lr_min=0.0, critic_lr_cap=2e-4) == pytest.approx(5e-5)

    torch.manual_seed(5501)
    model = StrongholdPolicyNet(config=PolicyConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64))
    opt = build_ppo_optimizer(model, lr=2e-5, critic_lr=8e-5)
    assert len(opt.param_groups) == 2
    by_name = {pg["name"]: pg for pg in opt.param_groups}
    assert by_name["actor"]["lr"] == pytest.approx(2e-5)
    assert by_name["critic"]["lr"] == pytest.approx(8e-5)

    actor_ids = {id(p) for p in by_name["actor"]["params"]}
    critic_ids = {id(p) for p in by_name["critic"]["params"]}
    all_ids = {id(p) for p in model.parameters()}
    vh_ids = {id(p) for p in model.value_head.parameters()}
    assert critic_ids == vh_ids
    assert actor_ids.isdisjoint(critic_ids)
    assert (actor_ids | critic_ids) == all_ids

    set_ppo_optimizer_lrs(opt, actor_lr=0.0, critic_lr=1e-2)
    assert by_name["actor"]["lr"] == pytest.approx(0.0)
    assert by_name["critic"]["lr"] == pytest.approx(1e-2)

    # With actor_lr=0 and critic_lr=1e-2, a joint PPO update moves value_head without moving actor weights
    n = 8
    types = torch.full((n,), TYPE_READY, dtype=torch.long)
    tm = torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool)
    tm[:, TYPE_READY] = True
    batch = {
        "cat_ids": torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        "cont_feats": torch.randn(n, NUM_TOKENS, CONT_DIM),
        "valid_mask": (torch.arange(NUM_TOKENS) < 4).expand(n, NUM_TOKENS).clone(),
        "a_type": types,
        "a_src": torch.full((n,), -1, dtype=torch.long),
        "a_tgt": torch.full((n,), -1, dtype=torch.long),
        "a_opt": torch.full((n,), -1, dtype=torch.long),
        "type_mask": tm,
        "src_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_src": torch.zeros(n, dtype=torch.bool),
        "band_mask": torch.zeros(n, model.num_bands, dtype=torch.bool),
        "has_band": torch.zeros(n, dtype=torch.bool),
        "tgt_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_tgt": torch.zeros(n, dtype=torch.bool),
        "opt_mask": torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": torch.zeros(n, dtype=torch.bool),
        "advantages": torch.linspace(-1.0, 1.0, n),
        "returns": torch.linspace(-2.0, 2.0, n),
    }
    with torch.no_grad():
        out = model.evaluate_batch(batch)
        batch["old_log_prob"] = out["log_prob"].clone()
        batch["values"] = out["value"].clone()

    actor_before = [p.detach().clone() for p in by_name["actor"]["params"]]
    critic_before = [p.detach().clone() for p in by_name["critic"]["params"]]
    stats = ppo_update(model, opt, batch, cfg=PPOConfig(ppo_epochs=1, minibatch_size=4, kl_coef=0.0, target_kl=0.0))
    assert "explained_var" in stats and torch.isfinite(torch.tensor(stats["explained_var"]))
    assert all(torch.equal(a, b) for a, b in zip(actor_before, by_name["actor"]["params"]))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, by_name["critic"]["params"]))


def test_ppo_update_explained_variance_edge_cases() -> None:
    """explained_var tracks prediction quality and degrades gracefully if values key is omitted."""
    torch.manual_seed(6601)
    model = StrongholdPolicyNet(config=PolicyConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64))
    n = 8
    types = torch.full((n,), TYPE_READY, dtype=torch.long)
    tm = torch.zeros(n, NUM_ACTION_TYPES, dtype=torch.bool)
    tm[:, TYPE_READY] = True
    returns = torch.linspace(-2.0, 2.0, n)
    base_batch = {
        "cat_ids": torch.zeros(n, NUM_TOKENS, NUM_CAT_FIELDS, dtype=torch.long),
        "cont_feats": torch.zeros(n, NUM_TOKENS, CONT_DIM),
        "valid_mask": (torch.arange(NUM_TOKENS) < 2).expand(n, NUM_TOKENS).clone(),
        "a_type": types,
        "a_src": torch.full((n,), -1, dtype=torch.long),
        "a_tgt": torch.full((n,), -1, dtype=torch.long),
        "a_opt": torch.full((n,), -1, dtype=torch.long),
        "type_mask": tm,
        "src_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_src": torch.zeros(n, dtype=torch.bool),
        "band_mask": torch.zeros(n, model.num_bands, dtype=torch.bool),
        "has_band": torch.zeros(n, dtype=torch.bool),
        "tgt_mask": torch.zeros(n, NUM_TOKENS, dtype=torch.bool),
        "has_tgt": torch.zeros(n, dtype=torch.bool),
        "opt_mask": torch.zeros(n, NUM_SUB_OPTS, dtype=torch.bool),
        "has_opt": torch.zeros(n, dtype=torch.bool),
        "advantages": torch.zeros(n),
        "returns": returns,
    }
    with torch.no_grad():
        base_batch["old_log_prob"] = model.evaluate_batch(base_batch)["log_prob"].clone()

    opt = build_ppo_optimizer(model, lr=0.0, critic_lr=0.0)
    cfg = PPOConfig(ppo_epochs=1, minibatch_size=8, kl_coef=0.0, target_kl=0.0)

    # Perfect predictions -> EV == 1.0
    s_perfect = ppo_update(model, opt, {**base_batch, "values": returns.clone()}, cfg=cfg)
    assert s_perfect["explained_var"] == pytest.approx(1.0, abs=1e-6)
    # Constant predictions -> EV == 0.0
    s_const = ppo_update(model, opt, {**base_batch, "values": torch.full_like(returns, 0.5)}, cfg=cfg)
    assert s_const["explained_var"] == pytest.approx(0.0, abs=1e-6)
    # Anti-correlated predictions -> EV < 0
    s_bad = ppo_update(model, opt, {**base_batch, "values": -returns.clone()}, cfg=cfg)
    assert s_bad["explained_var"] < -2.0
    # Missing "values" key -> safe finite 0.0
    s_missing = ppo_update(model, opt, base_batch, cfg=cfg)
    assert s_missing["explained_var"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("opening_mc", ["1", "0"])
def test_p0_launcher_flags_in_cold_and_v2_scripts(tmp_path: Path, opening_mc: str) -> None:
    """Both train_server_5m_v2_cold.sh and train_server_5m_v2.sh emit P0 defaults and handle toggling cleanly."""
    root = Path(__file__).resolve().parents[1]

    # 1. Cold launcher DRY_RUN
    env_cold = dict(os.environ, DRY_RUN="1", RUN_ID="p0_flag_test", ROOT_DIR=str(root), PPO_OPENING_MC_ADV=opening_mc)
    for k in ("PPO_GAE_LAMBDA_INTRA", "PPO_CRITIC_LR_MULT", "PPO_CRITIC_LR_MIN", "PPO_VF_COEF", "PPO_LP_LOSS_MODE", "EASY_LP_LOSS_PENALTY"):
        env_cold.pop(k, None)
    res = subprocess.run(
        ["bash", str(root / "scripts/train_server_5m_v2_cold.sh"), "easy"],
        env=env_cold, text=True, capture_output=True, check=True,
    )
    cmd_line = next(line for line in res.stdout.splitlines() if "stronghold_rl.ppo" in line)
    args = shlex.split(cmd_line)
    assert args[args.index("--gae-lambda-intra") + 1] == "0.95"
    assert args[args.index("--critic-lr-mult") + 1] == "4.0"
    assert args[args.index("--critic-lr-min") + 1] == "3e-5"
    assert args[args.index("--vf-coef") + 1] == "0.5"
    assert args[args.index("--lp-loss-mode") + 1] == "fraction"
    assert args[args.index("--lp-loss-penalty") + 1] == "-0.15"
    assert ("--opening-mc-adv" in args) == (opening_mc == "1")

    # 2. v2 launcher normal -> hard -> abyss with mock python
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "init.pt").touch()
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if args[0] == '-c': sys.exit(0)\n"
        "with open(os.environ['CAPTURE_FILE'], 'a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "for flag in ('--out', '--best-out'):\n"
        "    pathlib.Path(args[args.index(flag) + 1]).touch()\n"
    )
    fake_python.chmod(0o755)
    capture = tmp_path / "cmds.jsonl"
    env_v2 = dict(
        os.environ,
        ROOT_DIR=str(tmp_path),
        PYTHON_BIN=str(fake_python),
        CAPTURE_FILE=str(capture),
        LOG_FILE=str(tmp_path / "train.log"),
        NORMAL_INIT_CKPT=str(ckpt_dir / "init.pt"),
        PPO_OPENING_MC_ADV=opening_mc,
    )
    for k in (
        "PPO_GAE_LAMBDA_INTRA", "PPO_CRITIC_LR_MULT", "PPO_CRITIC_LR_MIN",
        "PPO_VF_COEF", "PPO_LP_LOSS_MODE",
        "NORMAL_LP_LOSS_PENALTY", "HARD_LP_LOSS_PENALTY", "ABYSS_LP_LOSS_PENALTY",
    ):
        env_v2.pop(k, None)
    subprocess.run(
        ["bash", str(root / "scripts/train_server_5m_v2.sh"), "ppo"],
        env=env_v2, text=True, capture_output=True, check=True,
    )
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(calls) == 3
    expected_lp = ["-0.15", "-0.05", "0.0"]
    for call, lp_pen in zip(calls, expected_lp):
        assert call[call.index("--gae-lambda-intra") + 1] == "0.95"
        assert call[call.index("--critic-lr-mult") + 1] == "4.0"
        assert call[call.index("--critic-lr-min") + 1] == "3e-5"
        assert call[call.index("--vf-coef") + 1] == "0.5"
        assert call[call.index("--lp-loss-mode") + 1] == "fraction"
        assert call[call.index("--lp-loss-penalty") + 1] == lp_pen
        assert ("--opening-mc-adv" in call) == (opening_mc == "1")


def test_ppo_cli_p0_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """End-to-end ppo.main() smoke test with warmup + joint PPO verifies CLI parsing, LRs, and ev logging."""
    torch.manual_seed(7101)
    cat = get_catalog()
    model = StrongholdPolicyNet(catalog=cat, config=PolicyConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64))
    init_ckpt = tmp_path / "init.pt"
    out_ckpt = tmp_path / "out.pt"
    save_checkpoint(model, init_ckpt)

    ppo_main(
        [
            "--modes", "mode_single_5",
            "--init-ckpt", str(init_ckpt),
            "--updates", "3",
            "--critic-warmup", "1",
            "--episodes-per-update", "2",
            "--workers", "1",
            "--sync-rollout",
            "--ppo-epochs", "1",
            "--minibatch-size", "64",
            "--lr", "2.5e-5",
            "--lr-end", "4e-6",
            "--critic-lr", "2e-4",
            "--critic-lr-mult", "4.0",
            "--critic-lr-min", "3e-5",
            "--vf-coef", "0.5",
            "--kl-coef", "0.0",
            "--round-discount",
            "--gae-lambda-intra", "0.95",
            "--opening-mc-adv",
            "--lp-loss-penalty", "-0.15",
            "--lp-loss-mode", "fraction",
            "--eval-episodes", "0",
            "--save-every", "0",
            "--device", "cpu",
            "--seed", "88100",
            "--out", str(out_ckpt),
        ]
    )
    out = capsys.readouterr().out
    assert out_ckpt.exists()
    assert "lp_loss=-0.15(fraction)" in out
    assert "opening_mc_adv=on" in out
    assert "critic_lr_mult=4 critic_lr_min=3.0e-05" in out
    warmup_line = next(line for line in out.splitlines() if "[WARMUP 01/01]" in line)
    ppo_first = next(line for line in out.splitlines() if "[PPO 02/03]" in line)
    ppo_last = next(line for line in out.splitlines() if "[PPO 03/03]" in line)
    assert "ev=" in warmup_line and "c_lr=2.0e-04" in warmup_line
    assert "ev=" in ppo_first and "lr=2.5e-05 c_lr=1.0e-04" in ppo_first
    assert "ev=" in ppo_last and "lr=4.0e-06 c_lr=3.0e-05" in ppo_last

