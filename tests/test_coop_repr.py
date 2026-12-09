"""Tests for P0 + P1 co-op representation, CTDE CoopPolicy, seat credit, and WinReplayBuffer."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import (
    BOARD_OFFSET,
    BOND_OFFSET,
    CONT_DIM,
    HAND_OFFSET,
    MATCH_STAGE_IDX,
    NUM_ACTION_TYPES,
    NUM_CAT_FIELDS,
    NUM_SUB_OPTS,
    NUM_TOKENS,
    SHOP_OFFSET,
    TYPE_LEVEL_UP,
    TYPE_READY,
    compute_team_pool_context,
    encode_frame,
)
from stronghold_rl.coop import (
    CoopPolicy,
    adapt_solo_cont_proj_state_dict,
    encode_coop_frame,
    load_coop_checkpoint,
)
from stronghold_rl.distributional import VALUE_BINS, auxiliary_loss, expected_value, two_hot_loss
from stronghold_rl.geometry import GEOM_DIM, get_range_geometry
from stronghold_rl.model import PolicyConfig, StrongholdPolicyNet
from stronghold_rl.ppo import PPOConfig, build_ppo_optimizer, ppo_update
from stronghold_rl.rollout import STRATEGIC_ACTION_TYPES
from stronghold_rl.seat_credit import (
    MODE_V1,
    MODE_V2,
    compute_coop_gae,
    compute_policy_weights,
    normalize_advantages_stratified,
    project_episode,
)
from stronghold_rl.win_replay import WinReplayBuffer, replay_update
from stronghold_sim import COOP_MODES, RoomClient, parse_coop_modes


def test_parse_coop_modes_and_strategic_level_up():
    assert parse_coop_modes("normal,hard") == ("mode_multi_normal", "mode_multi_hard")
    assert parse_coop_modes("all") == COOP_MODES
    assert TYPE_LEVEL_UP in STRATEGIC_ACTION_TYPES


def test_range_geometry_and_cont_dim_36_features():
    cat = get_catalog()
    geom = get_range_geometry(cat)
    assert geom.table.ndim == 5
    assert geom.table.shape[3] == 144
    assert geom.table.shape[4] == GEOM_DIM
    assert CONT_DIM == 36

    # Pick a valid chess unit and bond from catalog
    chess_id, cm = next(iter(cat.chess_meta.items()))
    core_bond_id = next(bid for bid, bi in cat.bond_to_idx.items() if cat.core_bond_mask[bi])
    core_bi = cat.bond_to_idx[core_bond_id]
    stage_id = next(iter(cat.stage_to_idx.keys()))

    own = {
        "lp": 20,
        "alive": True,
        "funds": 10,
        "deployCount": 1,
        "deployCap": 4,
        "stashCount": 0,
        "canReady": True,
        "bandId": None,
        "shop": {
            "level": 2,
            "maxLevel": 6,
            "upgradePrice": 4,
            "refreshPrice": 2,
            "freeRefreshes": 0,
            "frozen": False,
            "slots": [{"kind": "chess", "id": chess_id, "price": 3, "sold": False, "frozen": False}],
            "rewardOffer": None,
        },
        "command": None,
        "effects": [],
        "board": [
            {
                "uid": 101,
                "kind": "chess",
                "id": chess_id,
                "row": 9,
                "col": 5,
                "dir": "RIGHT",
                "golden": False,
                "count": 1,
                "items": [],
                "progress": {"current": 3, "total": 6},
                "showTag": [4],
                "garrisonTags": {"g": [9]},
            }
        ],
        "hand": [
            {"uid": 102, "kind": "chess", "id": chess_id, "golden": False, "count": 1, "items": []}
        ],
        "temp": [None] * 6 + [{"uid": 200, "kind": "item", "id": next(iter(cat.item_meta.keys()))}],
        "bonds": [{"bondId": core_bond_id, "active": True, "count": 3, "tier": 1, "layers": 650, "thresholds": [3, 6]}],
        "personalChoice": None,
        "commandDraft": None,
        "nextEnemies": [],
        "stats": {"leaks": 2, "kills": 5, "merges": 1},
    }
    mate_own = copy.deepcopy(own)
    mate_own["bonds"] = [{"bondId": core_bond_id, "active": True, "count": 4, "tier": 1, "layers": 600, "thresholds": [3, 6]}]
    frame = {
        "seat": 0,
        "phase": "PREP",
        "pub": {
            "round": 5,
            "lastRound": 14,
            "bossRound": 14,
            "hiddenRound": 15,
            "stageId": stage_id,
            "modeId": "mode_multi_hard",
            "difficulty": "HARD",
            "teamLp": 80,
            "players": [{"seat": s, "playerId": f"p{s}", "alive": True, "lp": 20} for s in range(4)],
        },
        "own": own,
        "team": [
            {"seat": 0, "own": own, "detail": None},
            {"seat": 1, "own": mate_own, "detail": None},
            {"seat": 2, "own": {"board": [], "hand": [], "temp": [], "bonds": []}, "detail": None},
            {"seat": 3, "own": {"board": [], "hand": [], "temp": [], "bonds": []}, "detail": None},
        ],
        "cactions": [[0]],
    }

    ctx = compute_team_pool_context(frame, cat, for_seat=0)
    assert ctx is not None
    assert ctx["team_total_layers"] == 1250
    assert core_bi in ctx["mate_core_reserved"]
    assert ctx["mate_base_copies"][cm.base_idx] == 2

    enc = encode_frame(frame, cat)
    # Overflow temp inventory (7 slots -> 121 + 2 = 123 tokens)
    assert enc.cat_ids.shape == (NUM_TOKENS + 2, NUM_CAT_FIELDS)
    assert enc.cont_feats.shape == (NUM_TOKENS + 2, CONT_DIM)
    assert enc.action_tree.token_count == NUM_TOKENS + 2

    # Board piece growth [28..30] preserved on board
    board_tok = BOARD_OFFSET + (9 - 9) * 9 + (5 - 2)
    assert enc.cont_feats[board_tok, 28].item() == pytest.approx(0.5, abs=1e-5)
    assert enc.cont_feats[board_tok, 29].item() > 0.0
    assert enc.cont_feats[board_tok, 30].item() > 0.0

    # Team bond & hidden round layers
    assert enc.cont_feats[BOND_OFFSET + core_bi, 12].item() == pytest.approx(0.5, abs=1e-5)
    assert enc.cont_feats[BOND_OFFSET + core_bi, 13].item() == pytest.approx(1.0)
    assert enc.cont_feats[MATCH_STAGE_IDX, 28].item() == pytest.approx(1250.0 / 1200.0, abs=1e-5)
    assert enc.cont_feats[MATCH_STAGE_IDX, 29].item() == pytest.approx(1.0)

    # Shared pool contention on hand and shop
    assert enc.cont_feats[HAND_OFFSET, 24].item() == pytest.approx(2.0 / 9.0, abs=1e-5)
    assert 0.0 <= enc.cont_feats[HAND_OFFSET, 25].item() < 1.0
    assert enc.cont_feats[SHOP_OFFSET, 20].item() == pytest.approx(2.0 / 9.0, abs=1e-5)


def test_live_coop_room_and_ctde_isolation():
    cat = get_catalog()
    cfg = PolicyConfig(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.0)
    model = CoopPolicy(cat, cfg, variant="team")
    model.eval()

    with RoomClient() as client:
        frame = client.reset(seed=20261209, mode_id="mode_multi_normal", compact=True, team_obs=True)
        assert not frame.get("terminal")
        assert len(frame["team"]) == 4
        assert len(frame["teamMeta"]) == 4
        assert "players" in frame["pub"] and "teamLp" in frame["pub"]

        # Step through 8 real co-op decisions using CoopPolicy
        prep = [0, 0, 0, 0]
        for _ in range(8):
            if frame.get("terminal"):
                break
            cat_t, cont_t, valid_t, decoder = encode_coop_frame(frame, cat, prep_by_seat=prep)
            act = model.act_batch_tensors(
                cat_t.unsqueeze(0),
                cont_t.unsqueeze(0),
                valid_t.unsqueeze(0),
                [decoder.mask_spec],
                deterministic=True,
                compute_value=True,
            )
            key = decoder.decode(act["a_type"][0], act["a_src"][0], act["a_tgt"][0], act["a_opt"][0])
            frame = client.step(frame["decision_id"], key)

        # Verify CTDE actor isolation on a non-terminal frame
        if not frame.get("terminal"):
            cat_a, cont_a, valid_a, dec_a = encode_coop_frame(frame, cat, prep_by_seat=prep)
            mut = copy.deepcopy(frame)
            other_seat = (int(mut["seat"]) + 1) % 4
            for entry in mut["team"]:
                if int(entry["seat"]) == other_seat:
                    entry["own"]["funds"] = 999
                    entry["own"]["stats"] = {"leaks": 50, "kills": 0, "merges": 0}
            cat_b, cont_b, valid_b, _ = encode_coop_frame(mut, cat, prep_by_seat=prep)

            # Give team_mid_out / team_out non-zero weights so actor actually uses team_encoder
            torch.manual_seed(0)
            model.team_mid_out.weight.data.normal_(0.0, 0.05)
            model.team_out.weight.data.normal_(0.0, 0.05)
            with torch.no_grad():
                ha = model.encode_tokens(cat_a.unsqueeze(0), cont_a.unsqueeze(0), valid_a.unsqueeze(0))
                hb = model.encode_tokens(cat_b.unsqueeze(0), cont_b.unsqueeze(0), valid_b.unsqueeze(0))
            torch.testing.assert_close(ha, hb, atol=1e-5, rtol=1e-5)


def test_solo_28dim_checkpoint_warm_start(tmp_path: Path):
    cat = get_catalog()
    cfg = PolicyConfig(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.0)
    solo = StrongholdPolicyNet(cat, cfg)
    sd = solo.state_dict()
    # Simulate legacy CONT_DIM=28 checkpoint
    sd["cont_proj.0.weight"] = sd["cont_proj.0.weight"][:, :28].clone()
    ckpt_path = tmp_path / "solo_v061.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": sd, "extra": {"step": 100}}, ckpt_path)

    adapted = adapt_solo_cont_proj_state_dict(sd)
    assert adapted["cont_proj.0.weight"].shape[1] == CONT_DIM
    assert torch.all(adapted["cont_proj.0.weight"][:, 28:] == 0.0)

    coop, extra = load_coop_checkpoint(ckpt_path, cat, variant="team", device="cpu")
    assert extra["step"] == 100
    assert isinstance(coop, CoopPolicy)
    assert coop.cont_proj[0].weight.shape[1] == CONT_DIM
    assert torch.all(coop.cont_proj[0].weight[:, 28:] == 0.0)


def test_seat_credit_gae_stratified_and_policy_weights():
    ep = [
        {"seat": 0, "reward": 0.1, "shared_reward": 0.1, "seat_rewards": [0.05, 0.0, 0.0, 0.0], "discount": 0.99, "round_end": False, "done": False, "value": 0.2, "a_type": 1},
        {"seat": 1, "reward": 0.2, "shared_reward": 0.2, "seat_rewards": [0.0, -0.05, 0.0, 0.0], "discount": 0.97, "round_end": True, "done": False, "value": 0.3, "a_type": 1},
        {"seat": 0, "reward": 1.0, "shared_reward": 1.0, "seat_rewards": [0.1, 0.0, 0.0, 0.0], "discount": 1.0, "round_end": True, "done": True, "value": 0.5, "a_type": 0},
    ]
    groups, proj_v1 = project_episode(ep, mode=MODE_V1)
    assert groups[0] == [0, 2]
    assert groups[1] == [1]
    assert proj_v1[0]["reward"] == pytest.approx(0.1 + 0.99 * 0.2)
    assert proj_v1[0]["round_end"] is True
    assert proj_v1[2]["done"] is True

    _, proj_v2 = project_episode(ep, mode=MODE_V2)
    assert proj_v2[0]["reward"] == pytest.approx((0.1 + 0.05) + 0.99 * (0.2 + 0.0))

    adv, ret = compute_coop_gae([ep], mode=MODE_V2, gae_lambda=0.95, gae_lambda_intra=0.9)
    assert adv.shape == (3,) and ret.shape == (3,)
    assert torch.isfinite(adv).all() and torch.isfinite(ret).all()

    modes = ["mode_multi_normal"] * 40 + ["mode_multi_hard"] * 40
    raw = torch.cat([torch.linspace(-1, 1, 40), torch.linspace(10, 20, 40)])
    normed = normalize_advantages_stratified(raw, modes, min_group_size=32)
    assert abs(float(normed[:40].mean())) < 1e-5
    assert abs(float(normed[40:].mean())) < 1e-5

    pw = compute_policy_weights(
        ["mode_multi_normal", "mode_multi_hard", "mode_multi_hard", "mode_multi_abyss"],
        [True, True, False, True],
        [14, 14, 13, 14],
        [14, 14, 14, 14],
    )
    assert pw.tolist() == pytest.approx([1.0, 2.0, 1.5, 3.0])


def test_coop_ppo_two_hot_aux_and_win_replay(tmp_path: Path):
    cat = get_catalog()
    cfg = PolicyConfig(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.0)
    model = CoopPolicy(cat, cfg, variant="team")
    opt = build_ppo_optimizer(model, lr=1e-4, critic_lr=3e-4)

    B = 8
    N = NUM_TOKENS
    cat_ids = torch.zeros((B, 5 * N, NUM_CAT_FIELDS), dtype=torch.long)
    cont_feats = torch.randn((B, 5 * N, CONT_DIM), dtype=torch.float32) * 0.1
    valid_mask = torch.ones((B, 5 * N), dtype=torch.bool)
    type_mask = torch.zeros((B, NUM_ACTION_TYPES), dtype=torch.bool)
    type_mask[:, TYPE_READY] = True
    src_mask = torch.zeros((B, N), dtype=torch.bool)
    band_mask = torch.zeros((B, model.num_bands), dtype=torch.bool)
    tgt_mask = torch.zeros((B, N), dtype=torch.bool)
    opt_mask = torch.zeros((B, NUM_SUB_OPTS), dtype=torch.bool)

    rollout = {
        "cat_ids": cat_ids,
        "cont_feats": cont_feats,
        "valid_mask": valid_mask,
        "a_type": torch.full((B,), TYPE_READY, dtype=torch.long),
        "a_src": torch.zeros(B, dtype=torch.long),
        "a_tgt": torch.zeros(B, dtype=torch.long),
        "a_opt": torch.zeros(B, dtype=torch.long),
        "type_mask": type_mask,
        "src_mask": src_mask,
        "has_src": torch.zeros(B, dtype=torch.bool),
        "band_mask": band_mask,
        "has_band": torch.zeros(B, dtype=torch.bool),
        "tgt_mask": tgt_mask,
        "has_tgt": torch.zeros(B, dtype=torch.bool),
        "opt_mask": opt_mask,
        "has_opt": torch.zeros(B, dtype=torch.bool),
        "old_log_prob": torch.zeros(B, dtype=torch.float32),
        "ref_log_prob": torch.zeros(B, dtype=torch.float32),
        "advantages": torch.randn(B, dtype=torch.float32),
        "returns": torch.linspace(-1.0, 1.0, B),
        "values": torch.zeros(B, dtype=torch.float32),
        "policy_weight": torch.ones(B, dtype=torch.float32) * 1.5,
        "aux_victory": torch.ones(B, dtype=torch.float32),
        "aux_rounds": torch.full((B,), 0.8, dtype=torch.float32),
        "aux_boss_dmg": torch.full((B,), 0.5, dtype=torch.float32),
        "aux_next_lp_loss": torch.full((B,), 0.1, dtype=torch.float32),
    }

    ppo_cfg = PPOConfig(ppo_epochs=1, minibatch_size=4, aux_coef=0.25, ref_huber_delta=1.0, kl_coef=0.05)
    stats = ppo_update(model, opt, rollout, cfg=ppo_cfg, device="cpu")
    assert stats["value_loss"] > 0.0
    assert stats["aux_loss"] > 0.0

    # WinReplayBuffer extract, save/load, and replay_update
    buf = WinReplayBuffer(capacity=8, modes=("mode_multi_hard",))
    ep_rows = [{k: v[i] for k, v in rollout.items()} for i in range(B)]
    extracted = buf.extract_qualified([ep_rows], [{"mode": "mode_multi_hard", "victory": True}], rollout["returns"])
    assert buf.add_extracted(extracted) == 1
    buf_path = tmp_path / "win_replay.pt"
    buf.save(buf_path)

    buf2 = WinReplayBuffer(capacity=8, modes=("mode_multi_hard",))
    assert buf2.load(buf_path)
    assert len(buf2) == 1 and buf2.num_transitions == B
    rstats = replay_update(model, opt, buf2, batch_size=4, minibatch_size=4, steps=1, coef=0.25, aux_coef=0.25, device="cpu")
    assert rstats["replay_steps"] == 1.0
    assert rstats["replay_loss"] > 0.0


def test_coop_bc_and_ppo_cli_smoke(tmp_path: Path):
    from stronghold_rl import coop_train

    bc_ckpt = tmp_path / "coop_bc.pt"
    ppo_dir = tmp_path / "coop_ppo"

    coop_train.main(
        [
            "bc",
            "--modes",
            "normal",
            "--episodes",
            "1",
            "--workers",
            "1",
            "--d-model",
            "64",
            "--n-layers",
            "2",
            "--n-heads",
            "4",
            "--dim-ff",
            "128",
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--eval-episodes",
            "0",
            "--device",
            "cpu",
            "--out",
            str(bc_ckpt),
        ]
    )
    assert bc_ckpt.is_file()

    coop_train.main(
        [
            "ppo",
            "--init-ckpt",
            str(bc_ckpt),
            "--modes",
            "normal",
            "--updates",
            "1",
            "--episodes-per-update",
            "1",
            "--workers",
            "1",
            "--critic-warmup",
            "0",
            "--ppo-epochs",
            "1",
            "--minibatch-size",
            "32",
            "--max-prep-steps",
            "12",
            "--eval-every",
            "1",
            "--eval-episodes",
            "1",
            "--device",
            "cpu",
            "--out-dir",
            str(ppo_dir),
        ]
    )
    assert (ppo_dir / "last.pt").is_file()
    assert (ppo_dir / "best.pt").is_file()
    assert (ppo_dir / "metrics.jsonl").is_file()
