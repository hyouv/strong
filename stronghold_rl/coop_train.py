"""4-seat co-op Behavior Cloning (BC) and Masked PPO training + evaluation CLI.

Uses CoopPolicy (Cross-Seat Transformer + CTDE Two-Hot Critic + 4-task aux head),
per-seat clock-projected GAE (`seat_local_plus_team_reward_v2`), mode-stratified
advantage normalization, Huber KL anchor, and Hard/Abyss WinReplayBuffer.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import gzip
import io
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None

import numpy as np
import torch
import torch.nn as nn

from stronghold_sim import COOP_MODES, RoomPool, parse_coop_modes

from .bc import describe_device, resolve_device
from .catalog import GameCatalog, get_catalog
from .codec import (
    ActionMaskSpec,
    FastActionDecoder,
    NO_ARG,
    NUM_ACTION_TYPES,
    NUM_SUB_OPTS,
    NUM_TOKENS,
    TYPE_BAND,
    TYPE_BAND_SKIP,
    TYPE_BOND_GROUP,
)
from .coop import CoopPolicy, encode_coop_frame, load_coop_checkpoint
from .distributional import auxiliary_loss, two_hot_loss
from .model import PolicyConfig, amp_autocast
from .ppo import (
    PPOConfig,
    build_ppo_optimizer,
    compute_critic_ppo_lr,
    ppo_update,
    set_ppo_optimizer_lrs,
)
from .rollout import STRATEGIC_ACTION_TYPES
from .seat_credit import (
    MODE_V2,
    compute_coop_gae,
    compute_policy_weights,
    normalize_advantages_stratified,
)
from .win_replay import AUX_KEYS, WinReplayBuffer, replay_update

OPENING_TYPES: frozenset[int] = frozenset({TYPE_BOND_GROUP, TYPE_BAND, TYPE_BAND_SKIP})


def _loads_json(raw: bytes | str) -> Any:
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)


def save_coop_checkpoint(
    path: str | Path,
    model: CoopPolicy,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a native CoopPolicy checkpoint loadable by `load_coop_checkpoint`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "coop": {"variant": model.variant},
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "extra": dict(extra or {}),
        },
        tmp,
    )
    tmp.replace(p)
    return p


def _decoder_key_to_tuple(decoder: FastActionDecoder, action_key: int) -> tuple[int, int, int, int] | None:
    for a_type, k in decoder.type_to_key.items():
        if k == action_key:
            return (a_type, NO_ARG, NO_ARG, NO_ARG)
    for (a_type, src), k in decoder.src_to_key.items():
        if k == action_key:
            return (a_type, src, NO_ARG, NO_ARG)
    for (a_type, src, tgt), k in decoder.tgt_to_key.items():
        if k == action_key:
            return (a_type, src, tgt, NO_ARG)
    for (a_type, src, tgt, opt), k in decoder.opt_to_key.items():
        if k == action_key:
            return (a_type, src, tgt, opt)
    return None


def _extract_masks_from_spec(
    spec: ActionMaskSpec,
    a_type: int,
    a_src: int,
    a_tgt: int,
    a_opt: int,
    n_tokens: int,
) -> dict[str, Any]:
    type_mask = torch.tensor(list(spec.type_mask_bytes), dtype=torch.bool)
    has_band = a_type == TYPE_BAND and a_src != NO_ARG
    has_src = a_type != TYPE_BAND and a_src != NO_ARG
    has_tgt = a_tgt != NO_ARG
    has_opt = a_opt != NO_ARG

    src_mask = torch.zeros(n_tokens, dtype=torch.bool)
    band_mask = torch.zeros(spec.num_bands, dtype=torch.bool)
    tgt_mask = torch.zeros(n_tokens, dtype=torch.bool)
    opt_mask = torch.zeros(NUM_SUB_OPTS, dtype=torch.bool)

    if has_band:
        for b in spec.src_keys.get(TYPE_BAND, ()):
            band_mask[b] = True
    elif has_src:
        for s in spec.src_keys.get(a_type, ()):
            if 0 <= s < n_tokens:
                src_mask[s] = True

    if has_tgt:
        for t in spec.tgt_keys.get((a_type, a_src), ()):
            if 0 <= t < n_tokens:
                tgt_mask[t] = True

    if has_opt:
        bits = spec.opt_bits.get((a_type, a_src, a_tgt), 0)
        for o in range(NUM_SUB_OPTS):
            if bits & (1 << o):
                opt_mask[o] = True

    return {
        "type_mask": type_mask,
        "src_mask": src_mask,
        "has_src": has_src,
        "band_mask": band_mask,
        "has_band": has_band,
        "tgt_mask": tgt_mask,
        "has_tgt": has_tgt,
        "opt_mask": opt_mask,
        "has_opt": has_opt,
    }


def _pad_coop_obs_tensors(
    items: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pad a list of `(cat_ids, cont_feats, valid_mask)` with widths `5*N_i` to `5*max_N`."""
    max_n = max(int(c.shape[0]) // 5 for c, _, _ in items)
    target_seq = 5 * max_n

    def _pad(t: torch.Tensor, val: int | float | bool) -> torch.Tensor:
        seq = int(t.shape[0])
        if seq == target_seq:
            return t
        cur_n = seq // 5
        blocks = t.reshape(5, cur_n, *t.shape[1:])
        out = t.new_full((5, max_n, *t.shape[1:]), val)
        out[:, :cur_n] = blocks
        return out.reshape(target_seq, *t.shape[1:])

    cat = torch.stack([_pad(c, 0) for c, _, _ in items])
    cont = torch.stack([_pad(f, 0.0) for _, f, _ in items])
    valid = torch.stack([_pad(v, False) for _, _, v in items])
    return cat, cont, valid, max_n


def _collate_coop_rows(
    rows: Sequence[Mapping[str, Any]],
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Collate variable-width 5*N co-op rows into a GPU/CPU tensor batch."""
    max_n = max(max(int(r["cat_ids"].shape[0]) // 5, int(r["src_mask"].shape[0])) for r in rows)
    target_seq = 5 * max_n

    def _pad_obs(t: torch.Tensor, val: int | float | bool) -> torch.Tensor:
        seq = int(t.shape[0])
        if seq == target_seq:
            return t
        cur_n = seq // 5
        blocks = t.reshape(5, cur_n, *t.shape[1:])
        out = t.new_full((5, max_n, *t.shape[1:]), val)
        out[:, :cur_n] = blocks
        return out.reshape(target_seq, *t.shape[1:])

    def _pad_mask(t: torch.Tensor) -> torch.Tensor:
        cur = int(t.shape[0])
        if cur == max_n:
            return t
        out = torch.zeros(max_n, dtype=torch.bool)
        out[:cur] = t
        return out

    batch: dict[str, torch.Tensor] = {
        "cat_ids": torch.stack([_pad_obs(r["cat_ids"], 0).long() for r in rows]).to(device, non_blocking=True),
        "cont_feats": torch.stack([_pad_obs(r["cont_feats"], 0.0).float() for r in rows]).to(device, non_blocking=True),
        "valid_mask": torch.stack([_pad_obs(r["valid_mask"], False) for r in rows]).to(device, non_blocking=True),
        "a_type": torch.tensor([int(r["a_type"]) for r in rows], dtype=torch.long, device=device),
        "a_src": torch.tensor([int(r["a_src"]) for r in rows], dtype=torch.long, device=device),
        "a_tgt": torch.tensor([int(r["a_tgt"]) for r in rows], dtype=torch.long, device=device),
        "a_opt": torch.tensor([int(r["a_opt"]) for r in rows], dtype=torch.long, device=device),
        "type_mask": torch.stack([r["type_mask"] for r in rows]).to(device, non_blocking=True),
        "src_mask": torch.stack([_pad_mask(r["src_mask"]) for r in rows]).to(device, non_blocking=True),
        "has_src": torch.tensor([bool(r["has_src"]) for r in rows], dtype=torch.bool, device=device),
        "band_mask": torch.stack([r["band_mask"] for r in rows]).to(device, non_blocking=True),
        "has_band": torch.tensor([bool(r["has_band"]) for r in rows], dtype=torch.bool, device=device),
        "tgt_mask": torch.stack([_pad_mask(r["tgt_mask"]) for r in rows]).to(device, non_blocking=True),
        "has_tgt": torch.tensor([bool(r["has_tgt"]) for r in rows], dtype=torch.bool, device=device),
        "opt_mask": torch.stack([r["opt_mask"] for r in rows]).to(device, non_blocking=True),
        "has_opt": torch.tensor([bool(r["has_opt"]) for r in rows], dtype=torch.bool, device=device),
    }
    for key in ("returns", "old_log_prob", "advantages", "values", "ref_log_prob", "policy_weight", *AUX_KEYS):
        if key in rows[0]:
            batch[key] = torch.tensor([float(r[key]) for r in rows], dtype=torch.float32, device=device)
    if "is_strategic" in rows[0]:
        batch["is_strategic"] = torch.tensor([bool(r["is_strategic"]) for r in rows], dtype=torch.bool, device=device)
    return batch


def _seat_lps(pub: Mapping[str, Any]) -> list[int]:
    lps = [0, 0, 0, 0]
    for p in pub.get("players") or ():
        s = int(p.get("seat", -1))
        if 0 <= s < 4:
            lps[s] = max(0, int(p.get("lp") or 0))
    return lps


# ---------------------------------------------------------------------------
# 4-seat Co-op Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_policy_coop(
    model: CoopPolicy,
    modes: Sequence[str],
    episodes_per_mode: int = 16,
    *,
    seed_base: int = 90000,
    num_workers: int = 8,
    max_prep_steps: int = 80,
    device: torch.device | str = "cpu",
    amp_bf16: bool = False,
    catalog: GameCatalog | None = None,
) -> dict[str, Any]:
    """Evaluate a CoopPolicy deterministically across 4-seat co-op modes."""
    cat = catalog if catalog is not None else get_catalog()
    model.eval()
    t0 = time.perf_counter()

    schedule: list[tuple[str, int]] = []
    for mi, m in enumerate(modes):
        for ei in range(episodes_per_mode):
            schedule.append((m, seed_base + mi * 10000 + ei))

    n_workers = max(1, min(int(num_workers), len(schedule)))
    results_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    with RoomPool(n_workers) as pool:
        next_idx = 0
        active: dict[int, dict[str, Any]] = {}
        ep_mode: dict[int, str] = {}
        ep_prep: dict[int, list[int]] = {}
        ep_round: dict[int, int] = {}

        init_cmds: dict[int, dict[str, Any]] = {}
        for w in range(n_workers):
            if next_idx < len(schedule):
                m, sd = schedule[next_idx]
                next_idx += 1
                ep_mode[w] = m
                ep_prep[w] = [0, 0, 0, 0]
                ep_round[w] = -1
                init_cmds[w] = {"op": "reset", "seed": sd, "modeId": m, "compact": True, "team_obs": True}
        active.update(pool.exchange(init_cmds))

        while active:
            step_cmds: dict[int, dict[str, Any]] = {}
            batch_w: list[int] = []
            batch_frames: list[dict[str, Any]] = []
            batch_obs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            batch_decoders: list[FastActionDecoder] = []

            for w, frame in active.items():
                rnd = int(frame["pub"].get("round") or 0)
                if rnd != ep_round[w]:
                    ep_round[w] = rnd
                    ep_prep[w] = [0, 0, 0, 0]
                seat = int(frame["seat"])
                cat_t, cont_t, valid_t, decoder = encode_coop_frame(frame, cat, prep_by_seat=ep_prep[w])
                if frame["phase"] == "PREP" and ep_prep[w][seat] >= max_prep_steps:
                    action_key = decoder.pick_force_unblock_action()
                    step_cmds[w] = {"op": "step", "decision_id": frame["decision_id"], "action_key": action_key}
                else:
                    batch_w.append(w)
                    batch_frames.append(frame)
                    batch_obs.append((cat_t, cont_t, valid_t))
                    batch_decoders.append(decoder)

            if batch_w:
                cat_b, cont_b, valid_b, _ = _pad_coop_obs_tensors(batch_obs)
                out = model.act_batch_tensors(
                    cat_b,
                    cont_b,
                    valid_b,
                    [d.mask_spec for d in batch_decoders],
                    deterministic=True,
                    temperature=1.0,
                    device=device,
                    amp_bf16=amp_bf16,
                    compute_value=False,
                )
                for i, (w, frame, dec) in enumerate(zip(batch_w, batch_frames, batch_decoders)):
                    a_key = dec.decode(out["a_type"][i], out["a_src"][i], out["a_tgt"][i], out["a_opt"][i])
                    if frame["phase"] == "PREP":
                        ep_prep[w][int(frame["seat"])] += 1
                    step_cmds[w] = {"op": "step", "decision_id": frame["decision_id"], "action_key": a_key}

            replies = pool.exchange(step_cmds)
            reset_cmds: dict[int, dict[str, Any]] = {}
            next_active: dict[int, dict[str, Any]] = {}
            for w, rep in replies.items():
                if rep.get("terminal"):
                    m = ep_mode[w]
                    results_by_mode[m].append(
                        {
                            "victory": bool(rep.get("victory")),
                            "rounds_passed": int(rep.get("roundsPassed") or 0),
                            "hidden_cleared": bool(rep.get("hiddenCleared")),
                            "boss_dmg_ratio": float(rep.get("bossDmgRatio") or 0.0),
                        }
                    )
                    if next_idx < len(schedule):
                        nm, sd = schedule[next_idx]
                        next_idx += 1
                        ep_mode[w] = nm
                        ep_prep[w] = [0, 0, 0, 0]
                        ep_round[w] = -1
                        reset_cmds[w] = {"op": "reset", "seed": sd, "modeId": nm, "compact": True, "team_obs": True}
                else:
                    next_active[w] = rep
            if reset_cmds:
                next_active.update(pool.exchange(reset_cmds))
            active = next_active

    per_mode: dict[str, dict[str, float]] = {}
    all_wins: list[float] = []
    all_rounds: list[float] = []
    for m in modes:
        rows = results_by_mode[m]
        n = max(1, len(rows))
        wr = sum(1 for r in rows if r["victory"]) / n
        ar = sum(r["rounds_passed"] for r in rows) / n
        hc = sum(1 for r in rows if r["hidden_cleared"]) / n
        bd = sum(r["boss_dmg_ratio"] for r in rows) / n
        per_mode[m] = {
            "episodes": float(len(rows)),
            "win_rate": round(wr, 4),
            "avg_rounds": round(ar, 2),
            "hidden_clear_rate": round(hc, 4),
            "avg_boss_dmg": round(bd, 4),
        }
        all_wins.append(wr)
        all_rounds.append(ar)

    return {
        "per_mode": per_mode,
        "mean_win_rate": round(sum(all_wins) / max(1, len(all_wins)), 4),
        "mean_avg_rounds": round(sum(all_rounds) / max(1, len(all_rounds)), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4-seat Co-op Behavior Cloning (BC)
# ---------------------------------------------------------------------------


def _parse_coop_replay(
    replay_gz: bytes,
    catalog: GameCatalog,
    *,
    gamma_round: float = 0.97,
    victory_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decode one compressed 4-seat teacher replay into compact training rows."""
    raw_lines: list[dict[str, Any]] = []
    with gzip.GzipFile(fileobj=io.BytesIO(replay_gz), mode="rb") as gz:
        for line in gz:
            if line.strip():
                raw_lines.append(_loads_json(line))

    if len(raw_lines) < 3 or not raw_lines[-1].get("terminal"):
        return [], {"kept": False, "victory": False, "rounds_passed": 0}

    term = raw_lines[-1]
    victory = bool(term.get("victory"))
    rounds_passed = int(term.get("roundsPassed") or 0)
    last_round = max(1, int(term.get("lastRound") or 14))
    boss_dmg = float(term.get("bossDmgRatio") or (1.0 if victory else 0.0))
    summary = {"kept": True, "victory": victory, "rounds_passed": rounds_passed, "boss_dmg": boss_dmg}
    if victory_only and not victory:
        summary["kept"] = False
        return [], summary

    step_items = raw_lines[1:-1]
    rows: list[dict[str, Any]] = []
    prep_by_seat = [0, 0, 0, 0]
    prev_round = -1
    prev_lps: list[int] | None = None
    step_rounds: list[int] = []
    step_seats: list[int] = []
    step_lps: list[list[int]] = []

    for item in step_items:
        frame = item.get("frame")
        idx = int(item.get("index", -1))
        if frame is None or idx < 0:
            continue
        rnd = int(frame["pub"].get("round") or 0)
        seat = int(frame["seat"])
        lps = _seat_lps(frame["pub"])
        if rnd != prev_round:
            prep_by_seat = [0, 0, 0, 0]
            prev_round = rnd
        cat_t, cont_t, valid_t, decoder = encode_coop_frame(frame, catalog, prep_by_seat=prep_by_seat)
        if frame["phase"] == "PREP":
            prep_by_seat[seat] += 1
        tup = _decoder_key_to_tuple(decoder, idx)
        if tup is None:
            continue
        a_type, a_src, a_tgt, a_opt = tup
        n_tokens = int(cat_t.shape[0]) // 5
        masks = _extract_masks_from_spec(decoder.mask_spec, a_type, a_src, a_tgt, a_opt, n_tokens)
        rows.append(
            {
                "cat_ids": cat_t.to(torch.int16),
                "cont_feats": cont_t.to(torch.float16),
                "valid_mask": valid_t,
                "a_type": a_type,
                "a_src": a_src,
                "a_tgt": a_tgt,
                "a_opt": a_opt,
                **masks,
                "aux_victory": 1.0 if victory else 0.0,
                "aux_rounds": min(1.0, float(rounds_passed) / float(last_round)),
                "aux_boss_dmg": max(0.0, min(1.0, boss_dmg)),
                "aux_next_lp_loss": 0.0,
                "returns": 0.0,
            }
        )
        step_rounds.append(rnd)
        step_seats.append(seat)
        step_lps.append(lps)
        prev_lps = lps

    if not rows:
        return [], summary

    # Compute round-level LP loss targets and round-discounted returns for Two-Hot Critic warm-up.
    round_lp_loss: dict[int, list[float]] = {}
    first_lps_by_round: dict[int, list[int]] = {}
    for rnd, lps in zip(step_rounds, step_lps):
        if rnd not in first_lps_by_round:
            first_lps_by_round[rnd] = lps
    sorted_rnds = sorted(first_lps_by_round.keys())
    for i, r in enumerate(sorted_rnds):
        if i + 1 < len(sorted_rnds):
            nxt = first_lps_by_round[sorted_rnds[i + 1]]
            cur = first_lps_by_round[r]
            round_lp_loss[r] = [max(0.0, float(cur[s] - nxt[s])) for s in range(4)]
        else:
            round_lp_loss[r] = [0.0, 0.0, 0.0, 0.0]

    term_val = 1.0 if victory else (-1.0 + 0.5 * boss_dmg)
    max_r = max(step_rounds)
    for row, rnd, seat in zip(rows, step_rounds, step_seats):
        loss_s = round_lp_loss.get(rnd, [0.0, 0.0, 0.0, 0.0])[seat]
        row["aux_next_lp_loss"] = min(1.0, loss_s / 30.0)
        rem_rounds = max(0, max_r - rnd)
        # Approximate discounted return in [-4, 4] matching PPO reward scale
        survive_credit = 0.06 * rem_rounds
        ret = (gamma_round ** rem_rounds) * term_val + survive_credit - 0.025 * loss_s
        row["returns"] = max(-4.0, min(4.0, float(ret)))

    return rows, summary


def generate_coop_bc_dataset(
    modes: Sequence[str],
    num_episodes: int,
    *,
    seed_base: int = 1000,
    num_workers: int = 8,
    turn_order: str = "interleaved",
    victory_only: bool = False,
    gamma_round: float = 0.97,
    catalog: GameCatalog | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate 4-seat co-op teacher trajectories in parallel and encode with `team_obs=True`."""
    cat = catalog if catalog is not None else get_catalog()
    t0 = time.perf_counter()
    jobs = [(modes[i % len(modes)], seed_base + i) for i in range(num_episodes)]
    n_workers = max(1, min(int(num_workers), len(jobs)))

    all_rows: list[dict[str, Any]] = []
    wins = 0
    kept_eps = 0
    total_rounds = 0

    with RoomPool(n_workers) as pool:
        cursor = 0
        while cursor < len(jobs):
            batch = jobs[cursor : cursor + n_workers]
            cursor += len(batch)
            cmds = {
                w: {
                    "op": "examples_memory",
                    "modeId": m,
                    "seed": sd,
                    "memory_limit": 128 * 1024 * 1024,
                    "turn_order": turn_order,
                    "team_obs": True,
                }
                for w, (m, sd) in enumerate(batch)
            }
            replies = pool.exchange(cmds)
            for w in range(len(batch)):
                rep = replies[w]
                rows, info = _parse_coop_replay(
                    rep["replay"], cat, gamma_round=gamma_round, victory_only=victory_only
                )
                if info["victory"]:
                    wins += 1
                total_rounds += info["rounds_passed"]
                if info["kept"] and rows:
                    kept_eps += 1
                    all_rows.extend(rows)

    stats = {
        "episodes_generated": len(jobs),
        "episodes_kept": kept_eps,
        "teacher_win_rate": round(wins / max(1, len(jobs)), 4),
        "teacher_avg_rounds": round(total_rounds / max(1, len(jobs)), 2),
        "transitions": len(all_rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return all_rows, stats


def run_bc(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    modes = parse_coop_modes(args.modes)
    eval_modes = parse_coop_modes(args.eval_modes) if args.eval_modes else modes
    cat = get_catalog()

    print(f"[coop-bc] device={describe_device(device)} amp_bf16={args.amp_bf16} modes={modes}", flush=True)

    cache_path = Path(args.dataset_cache) if args.dataset_cache else None
    if cache_path is not None and cache_path.is_file():
        print(f"[coop-bc] loading cached dataset from {cache_path}", flush=True)
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        rows = payload["rows"]
        gen_stats = payload.get("stats", {"transitions": len(rows)})
    else:
        rows, gen_stats = generate_coop_bc_dataset(
            modes,
            args.episodes,
            seed_base=args.seed,
            num_workers=args.workers,
            turn_order=args.turn_order,
            victory_only=args.victory_only,
            gamma_round=args.gamma_round,
            catalog=cat,
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"rows": rows, "stats": gen_stats}, cache_path)
            print(f"[coop-bc] saved dataset cache to {cache_path}", flush=True)

    print(f"[coop-bc] dataset: {json.dumps(gen_stats)}", flush=True)
    if not rows:
        raise RuntimeError("No BC transitions generated; try disabling --victory-only or increasing --episodes.")

    if args.init_ckpt:
        model, _ = load_coop_checkpoint(args.init_ckpt, cat, variant=args.variant, device=device)
        print(f"[coop-bc] warm-started CoopPolicy from {args.init_ckpt}", flush=True)
    else:
        cfg = PolicyConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            dim_ff=args.dim_ff,
            dropout=args.dropout,
        )
        model = CoopPolicy(cat, cfg, variant=args.variant).to(device)
        print(f"[coop-bc] initialized CoopPolicy from scratch: {cfg.to_dict()} variant={args.variant}", flush=True)

    model.configure_trainable("full")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[coop-bc] trainable params: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, args.epochs * math.ceil(len(rows) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    rng = random.Random(args.seed)
    indices = list(range(len(rows)))
    if str(device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        rng.shuffle(indices)
        model.train()
        sum_bc = 0.0
        sum_vf = 0.0
        sum_aux = 0.0
        sum_acc = 0.0
        n_batches = 0

        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start : start + args.batch_size]
            mb = _collate_coop_rows([rows[i] for i in batch_idx], device)
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device, args.amp_bf16):
                out = model.evaluate_batch(mb, label_smoothing=args.label_smoothing)
            bc_loss = out["bc_loss"].mean()
            vf_loss = two_hot_loss(out["value_logits"], mb["returns"], model.value_bins)
            aux_loss, _ = auxiliary_loss(out["aux_raw"], mb)
            loss = bc_loss + args.vf_coef * vf_loss + args.aux_coef * aux_loss
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
            optimizer.step()
            scheduler.step()

            sum_bc += float(bc_loss.item())
            sum_vf += float(vf_loss.item())
            sum_aux += float(aux_loss.item())
            sum_acc += float((out["pred_type"] == mb["a_type"]).float().mean().item())
            n_batches += 1

        print(
            f"[coop-bc] epoch={epoch}/{args.epochs} "
            f"bc={sum_bc / max(1, n_batches):.4f} "
            f"vf={sum_vf / max(1, n_batches):.4f} "
            f"aux={sum_aux / max(1, n_batches):.4f} "
            f"type_acc={sum_acc / max(1, n_batches):.3f} "
            f"lr={scheduler.get_last_lr()[0]:.2e} "
            f"sec={time.perf_counter() - t_ep:.1f}",
            flush=True,
        )

    eval_stats: dict[str, Any] = {}
    if args.eval_episodes > 0:
        eval_stats = evaluate_policy_coop(
            model,
            eval_modes,
            episodes_per_mode=args.eval_episodes,
            num_workers=args.workers,
            device=device,
            amp_bf16=args.amp_bf16,
            catalog=cat,
        )
        print(f"[coop-bc] eval: {json.dumps(eval_stats)}", flush=True)

    saved = save_coop_checkpoint(
        args.out,
        model,
        extra={"stage": "bc", "modes": list(modes), "gen_stats": gen_stats, "eval": eval_stats},
    )
    print(f"[coop-bc] saved checkpoint -> {saved}", flush=True)


# ---------------------------------------------------------------------------
# 4-seat Co-op PPO
# ---------------------------------------------------------------------------


@torch.no_grad()
def _compute_coop_ref_log_probs(
    ref_model: CoopPolicy,
    rows: Sequence[Mapping[str, Any]],
    *,
    chunk_size: int = 512,
    device: torch.device | str = "cpu",
    amp_bf16: bool = False,
) -> list[float]:
    ref_model.eval()
    out_lps: list[float] = []
    for start in range(0, len(rows), chunk_size):
        mb = _collate_coop_rows(rows[start : start + chunk_size], device)
        with amp_autocast(device, amp_bf16):
            res = ref_model.evaluate_batch(mb)
        out_lps.extend(res["log_prob"].detach().float().cpu().tolist())
    return out_lps


def collect_coop_rollout(
    model: CoopPolicy,
    modes: Sequence[str],
    num_episodes: int,
    *,
    seed_base: int,
    num_workers: int = 8,
    max_prep_steps: int = 80,
    temperature: float = 1.0,
    gamma_round: float = 0.97,
    step_penalty: float = -0.0005,
    round_survive_bonus: float = 0.06,
    lp_loss_penalty: float = -0.025,
    victory_reward: float = 1.0,
    defeat_reward: float = -1.0,
    boss_dmg_defeat_bonus: float = 0.5,
    hidden_clear_bonus: float = 0.5,
    device: torch.device | str = "cpu",
    amp_bf16: bool = False,
    catalog: GameCatalog | None = None,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    """Collect 4-seat co-op episodes with per-seat v2 rewards and auxiliary targets."""
    cat = catalog if catalog is not None else get_catalog()
    model.eval()
    t0 = time.perf_counter()

    schedule = [(modes[i % len(modes)], seed_base + i) for i in range(num_episodes)]
    n_workers = max(1, min(int(num_workers), len(schedule)))

    episodes: list[list[dict[str, Any]]] = []
    results: list[dict[str, Any]] = []
    forced_readies = 0

    with RoomPool(n_workers) as pool:
        next_idx = 0
        active: dict[int, dict[str, Any]] = {}
        ep_mode: dict[int, str] = {}
        ep_buf: dict[int, list[dict[str, Any]]] = {}
        ep_prep: dict[int, list[int]] = {}
        ep_round: dict[int, int] = {}
        ep_lps: dict[int, list[int]] = {}

        def _reset_state(w: int, m: str, sd: int) -> dict[str, Any]:
            ep_mode[w] = m
            ep_buf[w] = []
            ep_prep[w] = [0, 0, 0, 0]
            ep_round[w] = -1
            ep_lps[w] = [0, 0, 0, 0]
            return {"op": "reset", "seed": sd, "modeId": m, "compact": True, "team_obs": True}

        init_cmds: dict[int, dict[str, Any]] = {}
        for w in range(n_workers):
            if next_idx < len(schedule):
                m, sd = schedule[next_idx]
                next_idx += 1
                init_cmds[w] = _reset_state(w, m, sd)
        active.update(pool.exchange(init_cmds))

        while active:
            step_cmds: dict[int, dict[str, Any]] = {}
            batch_w: list[int] = []
            batch_frames: list[dict[str, Any]] = []
            batch_obs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            batch_decoders: list[FastActionDecoder] = []

            for w, frame in active.items():
                rnd = int(frame["pub"].get("round") or 0)
                cur_lps = _seat_lps(frame["pub"])
                if ep_buf[w] and ep_round[w] >= 0 and rnd > ep_round[w]:
                    r_delta = rnd - ep_round[w]
                    prev_lps = ep_lps[w]
                    lp_losses = [max(0, prev_lps[s] - cur_lps[s]) for s in range(4)]
                    last = ep_buf[w][-1]
                    last["shared_reward"] += round_survive_bonus * r_delta
                    for s in range(4):
                        last["seat_rewards"][s] += lp_loss_penalty * float(lp_losses[s])
                    last["round_end"] = True
                    last["discount"] = gamma_round
                    # Backfill aux_next_lp_loss for all steps from the just-finished round
                    prev_r = ep_round[w]
                    for row in reversed(ep_buf[w]):
                        if row["_round"] != prev_r:
                            break
                        row["aux_next_lp_loss"] = min(1.0, float(lp_losses[row["seat"]]) / 30.0)
                    ep_prep[w] = [0, 0, 0, 0]
                elif rnd != ep_round[w]:
                    ep_prep[w] = [0, 0, 0, 0]

                ep_round[w] = rnd
                ep_lps[w] = cur_lps

                seat = int(frame["seat"])
                cat_t, cont_t, valid_t, decoder = encode_coop_frame(frame, cat, prep_by_seat=ep_prep[w])
                if frame["phase"] == "PREP" and ep_prep[w][seat] >= max_prep_steps:
                    forced_readies += 1
                    action_key = decoder.pick_force_unblock_action()
                    step_cmds[w] = {"op": "step", "decision_id": frame["decision_id"], "action_key": action_key}
                else:
                    batch_w.append(w)
                    batch_frames.append(frame)
                    batch_obs.append((cat_t, cont_t, valid_t))
                    batch_decoders.append(decoder)

            if batch_w:
                cat_b, cont_b, valid_b, _ = _pad_coop_obs_tensors(batch_obs)
                out = model.act_batch_tensors(
                    cat_b,
                    cont_b,
                    valid_b,
                    [d.mask_spec for d in batch_decoders],
                    deterministic=False,
                    temperature=temperature,
                    device=device,
                    amp_bf16=amp_bf16,
                    compute_value=True,
                )
                for i, (w, frame, obs_t, dec) in enumerate(zip(batch_w, batch_frames, batch_obs, batch_decoders)):
                    a_type = int(out["a_type"][i])
                    a_src = int(out["a_src"][i])
                    a_tgt = int(out["a_tgt"][i])
                    a_opt = int(out["a_opt"][i])
                    a_key = dec.decode(a_type, a_src, a_tgt, a_opt)
                    seat = int(frame["seat"])
                    is_prep = frame["phase"] == "PREP"
                    if is_prep:
                        ep_prep[w][seat] += 1
                    seat_rews = [0.0, 0.0, 0.0, 0.0]
                    if is_prep:
                        seat_rews[seat] = step_penalty
                    n_tok = int(obs_t[0].shape[0]) // 5
                    ep_buf[w].append(
                        {
                            "cat_ids": obs_t[0],
                            "cont_feats": obs_t[1],
                            "valid_mask": obs_t[2],
                            "a_type": a_type,
                            "a_src": a_src,
                            "a_tgt": a_tgt,
                            "a_opt": a_opt,
                            "type_mask": out["type_mask"][i],
                            "src_mask": out["src_mask"][i, :n_tok].clone(),
                            "has_src": bool(out["has_src"][i].item()),
                            "band_mask": out["band_mask"][i],
                            "has_band": bool(out["has_band"][i].item()),
                            "tgt_mask": out["tgt_mask"][i, :n_tok].clone(),
                            "has_tgt": bool(out["has_tgt"][i].item()),
                            "opt_mask": out["opt_mask"][i],
                            "has_opt": bool(out["has_opt"][i].item()),
                            "old_log_prob": float(out["log_prob"][i]),
                            "value": float(out["value"][i]),
                            "seat": seat,
                            "shared_reward": 0.0,
                            "seat_rewards": seat_rews,
                            "discount": 1.0,
                            "round_end": False,
                            "done": False,
                            "is_strategic": (not is_prep) or (a_type in STRATEGIC_ACTION_TYPES),
                            "mode": ep_mode[w],
                            "_round": ep_round[w],
                            "aux_next_lp_loss": 0.0,
                        }
                    )
                    step_cmds[w] = {"op": "step", "decision_id": frame["decision_id"], "action_key": a_key}

            replies = pool.exchange(step_cmds)
            reset_cmds: dict[int, dict[str, Any]] = {}
            next_active: dict[int, dict[str, Any]] = {}
            for w, rep in replies.items():
                if rep.get("terminal"):
                    win = bool(rep.get("victory"))
                    rnds = int(rep.get("roundsPassed") or 0)
                    last_rnd = max(1, int(rep.get("lastRound") or 14))
                    hid = bool(rep.get("hiddenCleared"))
                    boss_dmg = float(rep.get("bossDmgRatio") or (1.0 if win else 0.0))
                    if ep_buf[w]:
                        last = ep_buf[w][-1]
                        last["shared_reward"] += victory_reward if win else defeat_reward
                        if (not win) and boss_dmg_defeat_bonus != 0.0 and boss_dmg > 0.0:
                            last["shared_reward"] += boss_dmg_defeat_bonus * boss_dmg
                        if hid and hidden_clear_bonus != 0.0:
                            last["shared_reward"] += hidden_clear_bonus
                        # Terminal LP loss if reward_public is present
                        rp_players = (rep.get("reward_public") or {}).get("players") or ()
                        if rp_players:
                            term_lps = [0, 0, 0, 0]
                            for p in rp_players:
                                s = int(p.get("seat", -1))
                                if 0 <= s < 4:
                                    term_lps[s] = max(0, int(p.get("lp") or 0))
                            for s in range(4):
                                loss_s = max(0, ep_lps[w][s] - term_lps[s])
                                last["seat_rewards"][s] += lp_loss_penalty * float(loss_s)
                        last["done"] = True
                        aux_v = 1.0 if win else 0.0
                        aux_r = min(1.0, float(rnds) / float(last_rnd))
                        aux_b = max(0.0, min(1.0, boss_dmg))
                        for row in ep_buf[w]:
                            row["aux_victory"] = aux_v
                            row["aux_rounds"] = aux_r
                            row["aux_boss_dmg"] = aux_b
                            row["victory"] = win
                            row["rounds_passed"] = rnds
                            row["last_round"] = last_rnd
                        episodes.append(ep_buf[w])
                        results.append(
                            {
                                "mode": ep_mode[w],
                                "victory": win,
                                "rounds_passed": rnds,
                                "last_round": last_rnd,
                                "hidden_cleared": hid,
                                "boss_damage_ratio": boss_dmg,
                            }
                        )
                    if next_idx < len(schedule):
                        nm, sd = schedule[next_idx]
                        next_idx += 1
                        reset_cmds[w] = _reset_state(w, nm, sd)
                else:
                    next_active[w] = rep
            if reset_cmds:
                next_active.update(pool.exchange(reset_cmds))
            active = next_active

    n_eps = max(1, len(results))
    stats = {
        "episodes": len(results),
        "transitions": sum(len(ep) for ep in episodes),
        "win_rate": round(sum(1 for r in results if r["victory"]) / n_eps, 4),
        "avg_rounds": round(sum(r["rounds_passed"] for r in results) / n_eps, 2),
        "hidden_clears": sum(1 for r in results if r["hidden_cleared"]),
        "avg_boss_dmg": round(sum(r["boss_damage_ratio"] for r in results) / n_eps, 4),
        "forced_readies": forced_readies,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return episodes, results, stats


def run_ppo(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    modes = parse_coop_modes(args.modes)
    eval_modes = parse_coop_modes(args.eval_modes) if args.eval_modes else modes
    cat = get_catalog()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    model, _ = load_coop_checkpoint(args.init_ckpt, cat, variant=args.variant, device=device)
    model.configure_trainable("full")

    ref_model: CoopPolicy | None = None
    if args.kl_coef > 0.0:
        ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = build_ppo_optimizer(model, lr=args.lr, critic_lr=args.critic_lr)
    replay_modes = tuple(m for m in modes if m in ("mode_multi_hard", "mode_multi_abyss")) or ("mode_multi_hard", "mode_multi_abyss")
    win_replay = WinReplayBuffer(
        capacity=args.replay_capacity,
        modes=replay_modes,
        min_boss_damage=(args.replay_min_boss_dmg if args.replay_min_boss_dmg > 0 else None),
        seed=args.seed,
    )
    replay_path = out_dir / "win_replay.pt"
    if replay_path.is_file():
        win_replay.load(replay_path)

    ppo_cfg = PPOConfig(
        gamma_round=args.gamma_round,
        gae_lambda=args.gae_lambda,
        gae_lambda_intra=args.gae_lambda_intra,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        strategic_ent_mult=args.strategic_ent_mult,
        kl_coef=args.kl_coef,
        ref_huber_delta=args.ref_huber_delta,
        target_kl=args.target_kl,
        lr=args.lr,
        critic_lr=args.critic_lr,
        critic_lr_mult=args.critic_lr_mult,
        critic_warmup_updates=args.critic_warmup,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        amp_bf16=args.amp_bf16,
        aux_coef=args.aux_coef,
    )

    print(
        f"[coop-ppo] device={describe_device(device)} amp_bf16={args.amp_bf16} "
        f"modes={modes} init={args.init_ckpt} out={out_dir}",
        flush=True,
    )

    best_score = (-1.0, -1.0)
    for upd in range(1, args.updates + 1):
        progress = (upd - 1) / max(1, args.updates - 1)
        actor_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * progress))
        critic_only = upd <= args.critic_warmup
        critic_lr = (
            args.critic_lr
            if critic_only
            else compute_critic_ppo_lr(
                actor_lr, critic_lr_mult=args.critic_lr_mult, critic_lr_cap=args.critic_lr
            )
        )
        set_ppo_optimizer_lrs(optimizer, actor_lr=actor_lr, critic_lr=critic_lr)

        episodes, results, roll_stats = collect_coop_rollout(
            model,
            modes,
            args.episodes_per_update,
            seed_base=args.seed + (upd - 1) * max(64, args.episodes_per_update),
            num_workers=args.workers,
            max_prep_steps=args.max_prep_steps,
            temperature=args.temperature,
            gamma_round=args.gamma_round,
            device=device,
            amp_bf16=args.amp_bf16,
            catalog=cat,
        )

        adv, ret = compute_coop_gae(
            episodes,
            mode=MODE_V2,
            gae_lambda=args.gae_lambda,
            gae_lambda_intra=args.gae_lambda_intra,
            opening_types=OPENING_TYPES,
            opening_gae_lambda=1.0,
        )
        flat_rows = [row for ep in episodes for row in ep]
        row_modes = [row["mode"] for row in flat_rows]
        adv_norm = normalize_advantages_stratified(adv, row_modes)
        p_weights = compute_policy_weights(
            row_modes,
            [bool(r["victory"]) for r in flat_rows],
            [int(r["rounds_passed"]) for r in flat_rows],
            [int(r["last_round"]) for r in flat_rows],
            hard_win_weight=args.hard_win_weight,
            abyss_win_weight=args.abyss_win_weight,
            near_win_weight=args.near_win_weight,
        )

        if ref_model is not None and not critic_only:
            ref_lps = _compute_coop_ref_log_probs(
                ref_model, flat_rows, chunk_size=max(256, args.minibatch_size), device=device, amp_bf16=args.amp_bf16
            )
        else:
            ref_lps = None

        for i, row in enumerate(flat_rows):
            row["advantages"] = float(adv_norm[i].item())
            row["returns"] = float(ret[i].item())
            row["values"] = float(row["value"])
            row["policy_weight"] = float(p_weights[i].item())
            if ref_lps is not None:
                row["ref_log_prob"] = float(ref_lps[i])

        rollout_batch = _collate_coop_rows(flat_rows, "cpu")
        ppo_stats = ppo_update(
            model,
            optimizer,
            rollout_batch,
            cfg=ppo_cfg,
            critic_only=critic_only,
            device=device,
        )

        extracted = win_replay.extract_qualified(episodes, results, ret)
        win_replay.add_extracted(extracted)
        replay_stats: dict[str, float] = {}
        if not critic_only and args.replay_steps > 0 and args.replay_coef > 0.0:
            replay_stats = replay_update(
                model,
                optimizer,
                win_replay,
                batch_size=args.replay_batch_size,
                minibatch_size=min(args.minibatch_size, args.replay_batch_size),
                steps=args.replay_steps,
                coef=args.replay_coef,
                vf_coef=args.vf_coef,
                aux_coef=args.aux_coef,
                amp_bf16=args.amp_bf16,
                device=device,
            )

        record: dict[str, Any] = {
            "update": upd,
            "critic_only": critic_only,
            "actor_lr": round(actor_lr, 8),
            "critic_lr": round(critic_lr, 8),
            "rollout": roll_stats,
            "ppo": {k: round(float(v), 5) for k, v in ppo_stats.items()},
            "replay": {k: round(float(v), 5) for k, v in replay_stats.items()},
        }

        if args.eval_episodes > 0 and (upd % args.eval_every == 0 or upd == args.updates):
            ev = evaluate_policy_coop(
                model,
                eval_modes,
                episodes_per_mode=args.eval_episodes,
                num_workers=args.workers,
                max_prep_steps=args.max_prep_steps,
                device=device,
                amp_bf16=args.amp_bf16,
                catalog=cat,
            )
            record["eval"] = ev
            score = (ev["mean_win_rate"], ev["mean_avg_rounds"])
            if score > best_score:
                best_score = score
                save_coop_checkpoint(out_dir / "best.pt", model, extra={"update": upd, "eval": ev})
                print(
                    f"[coop-ppo] NEW BEST upd={upd} win={ev['mean_win_rate']:.3f} "
                    f"rounds={ev['mean_avg_rounds']:.2f} per_mode={ev['per_mode']}",
                    flush=True,
                )

        save_coop_checkpoint(out_dir / "last.pt", model, extra={"update": upd, "rollout": roll_stats})
        if win_replay.dirty:
            win_replay.save(replay_path)

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        print(
            f"[coop-ppo] upd={upd}/{args.updates} {'[CRITIC]' if critic_only else ''} "
            f"wr={roll_stats['win_rate']:.3f} rnd={roll_stats['avg_rounds']:.2f} "
            f"boss={roll_stats['avg_boss_dmg']:.3f} T={roll_stats['transitions']} "
            f"ploss={ppo_stats.get('policy_loss', 0.0):.4f} vloss={ppo_stats.get('value_loss', 0.0):.4f} "
            f"ev={ppo_stats.get('explained_var', 0.0):.3f} kl={ppo_stats.get('approx_kl', 0.0):.4f} "
            f"replay={len(win_replay)} sec={roll_stats['elapsed_sec']:.1f}",
            flush=True,
        )


def run_eval(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    modes = parse_coop_modes(args.modes)
    cat = get_catalog()
    model, _ = load_coop_checkpoint(args.ckpt, cat, variant=args.variant, device=device)
    ev = evaluate_policy_coop(
        model,
        modes,
        episodes_per_mode=args.episodes,
        seed_base=args.seed,
        num_workers=args.workers,
        max_prep_steps=args.max_prep_steps,
        device=device,
        amp_bf16=args.amp_bf16,
        catalog=cat,
    )
    print(json.dumps(ev, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="4-seat co-op BC / PPO / Eval CLI for Stronghold Protocol")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bc = sub.add_parser("bc", help="Generate 4-seat teacher replays and train CoopPolicy via BC")
    p_bc.add_argument("--modes", default="normal,hard", help="Co-op modes (e.g. normal,hard or all)")
    p_bc.add_argument("--eval-modes", default="", help="Eval modes (defaults to --modes)")
    p_bc.add_argument("--episodes", type=int, default=160, help="Total 4-seat teacher matches to generate")
    p_bc.add_argument("--seed", type=int, default=1000)
    p_bc.add_argument("--turn-order", choices=("serial", "interleaved"), default="interleaved")
    p_bc.add_argument("--workers", type=int, default=8)
    p_bc.add_argument("--victory-only", action="store_true")
    p_bc.add_argument("--dataset-cache", default="", help="Optional .pt cache for encoded BC dataset")
    p_bc.add_argument("--init-ckpt", default="", help="Optional solo or coop checkpoint for warm-start")
    p_bc.add_argument("--variant", choices=("team", "solo"), default="team")
    p_bc.add_argument("--d-model", type=int, default=384)
    p_bc.add_argument("--n-layers", type=int, default=8)
    p_bc.add_argument("--n-heads", type=int, default=8)
    p_bc.add_argument("--dim-ff", type=int, default=1024)
    p_bc.add_argument("--dropout", type=float, default=0.05)
    p_bc.add_argument("--epochs", type=int, default=12)
    p_bc.add_argument("--batch-size", type=int, default=256)
    p_bc.add_argument("--lr", type=float, default=3e-4)
    p_bc.add_argument("--weight-decay", type=float, default=1e-4)
    p_bc.add_argument("--label-smoothing", type=float, default=0.02)
    p_bc.add_argument("--vf-coef", type=float, default=0.5)
    p_bc.add_argument("--aux-coef", type=float, default=0.25)
    p_bc.add_argument("--grad-clip", type=float, default=1.0)
    p_bc.add_argument("--gamma-round", type=float, default=0.97)
    p_bc.add_argument("--eval-episodes", type=int, default=16)
    p_bc.add_argument("--amp-bf16", action="store_true")
    p_bc.add_argument("--device", default="auto")
    p_bc.add_argument("--out", required=True, help="Output BC checkpoint path")
    p_bc.set_defaults(func=run_bc)

    p_ppo = sub.add_parser("ppo", help="Fine-tune CoopPolicy via 4-seat CTDE Masked PPO")
    p_ppo.add_argument("--init-ckpt", required=True, help="Initial CoopPolicy (or solo) checkpoint")
    p_ppo.add_argument("--variant", choices=("team", "solo"), default="team")
    p_ppo.add_argument("--modes", default="normal,hard")
    p_ppo.add_argument("--eval-modes", default="")
    p_ppo.add_argument("--updates", type=int, default=120)
    p_ppo.add_argument("--episodes-per-update", type=int, default=32)
    p_ppo.add_argument("--workers", type=int, default=8)
    p_ppo.add_argument("--seed", type=int, default=20000)
    p_ppo.add_argument("--eval-every", type=int, default=10)
    p_ppo.add_argument("--eval-episodes", type=int, default=16)
    p_ppo.add_argument("--lr", type=float, default=2e-5)
    p_ppo.add_argument("--lr-end", type=float, default=5e-6)
    p_ppo.add_argument("--critic-lr", type=float, default=2e-4)
    p_ppo.add_argument("--critic-lr-mult", type=float, default=3.0)
    p_ppo.add_argument("--critic-warmup", type=int, default=3)
    p_ppo.add_argument("--ppo-epochs", type=int, default=2)
    p_ppo.add_argument("--minibatch-size", type=int, default=256)
    p_ppo.add_argument("--clip-eps", type=float, default=0.2)
    p_ppo.add_argument("--gamma-round", type=float, default=0.97)
    p_ppo.add_argument("--gae-lambda", type=float, default=0.95)
    p_ppo.add_argument("--gae-lambda-intra", type=float, default=1.0)
    p_ppo.add_argument("--vf-coef", type=float, default=0.5)
    p_ppo.add_argument("--aux-coef", type=float, default=0.25)
    p_ppo.add_argument("--ent-coef", type=float, default=0.008)
    p_ppo.add_argument("--strategic-ent-mult", type=float, default=1.5)
    p_ppo.add_argument("--kl-coef", type=float, default=0.05)
    p_ppo.add_argument("--ref-huber-delta", type=float, default=1.0)
    p_ppo.add_argument("--target-kl", type=float, default=0.04)
    p_ppo.add_argument("--hard-win-weight", type=float, default=2.0)
    p_ppo.add_argument("--abyss-win-weight", type=float, default=3.0)
    p_ppo.add_argument("--near-win-weight", type=float, default=1.5)
    p_ppo.add_argument("--replay-capacity", type=int, default=64)
    p_ppo.add_argument("--replay-steps", type=int, default=2)
    p_ppo.add_argument("--replay-coef", type=float, default=0.25)
    p_ppo.add_argument("--replay-batch-size", type=int, default=256)
    p_ppo.add_argument("--replay-min-boss-dmg", type=float, default=0.0)
    p_ppo.add_argument("--max-prep-steps", type=int, default=80)
    p_ppo.add_argument("--temperature", type=float, default=1.0)
    p_ppo.add_argument("--amp-bf16", action="store_true")
    p_ppo.add_argument("--device", default="auto")
    p_ppo.add_argument("--out-dir", default="checkpoints/coop_ppo_v1")
    p_ppo.set_defaults(func=run_ppo)

    p_eval = sub.add_parser("eval", help="Evaluate a CoopPolicy checkpoint")
    p_eval.add_argument("--ckpt", required=True)
    p_eval.add_argument("--variant", choices=("team", "solo"), default="team")
    p_eval.add_argument("--modes", default="normal,hard")
    p_eval.add_argument("--episodes", type=int, default=16)
    p_eval.add_argument("--seed", type=int, default=90000)
    p_eval.add_argument("--workers", type=int, default=8)
    p_eval.add_argument("--max-prep-steps", type=int, default=80)
    p_eval.add_argument("--amp-bf16", action="store_true")
    p_eval.add_argument("--device", default="auto")
    p_eval.set_defaults(func=run_eval)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
