"""Per-seat clock-projected credit assignment, mode-stratified GAE, and win upweighting for 4-seat co-op."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

MODE_V1 = "seat_shared_room_reward_v1"
MODE_V2 = "seat_local_plus_team_reward_v2"
MODES = (MODE_V1, MODE_V2)


def project_episode(
    episode: Sequence[Mapping[str, Any]],
    mode: str = MODE_V1,
) -> tuple[dict[int, list[int]], dict[int, dict[str, Any]]]:
    """Project a 4-seat room reward stream onto each seat's own decision clock."""
    if mode not in MODES:
        raise ValueError(f"Unsupported seat credit mode: {mode}")
    if not episode or not episode[-1]["done"] or any(r["done"] for r in episode[:-1]):
        raise ValueError("Expected a complete room with a single terminal transition")
    groups: dict[int, list[int]] = {seat: [] for seat in range(4)}
    for index, row in enumerate(episode):
        seat = row.get("seat")
        if seat not in groups:
            raise ValueError("Seat credit requires an explicit seat in [0, 3]")
        groups[seat].append(index)
    projected: dict[int, dict[str, Any]] = {}
    for seat, indices in groups.items():
        for j, start in enumerate(indices):
            stop = indices[j + 1] if j + 1 < len(indices) else len(episode)
            reward = 0.0
            discount = 1.0
            round_ends = 0
            for row in episode[start:stop]:
                if mode == MODE_V2:
                    if "shared_reward" not in row or "seat_rewards" not in row or len(row["seat_rewards"]) != 4:
                        raise ValueError("seat_local_plus_team_reward_v2 requires shared_reward and 4-element seat_rewards")
                    step_reward = float(row["shared_reward"]) + float(row["seat_rewards"][seat])
                else:
                    step_reward = float(row["reward"])
                reward += discount * step_reward
                discount *= float(row["discount"])
                round_ends += int(row["round_end"])
            if not math.isfinite(reward) or not 0.0 <= discount <= 1.0:
                raise FloatingPointError("Invalid seat interval reward/discount")
            projected[start] = {
                "reward": reward,
                "discount": discount,
                "round_end": round_ends > 0,
                "done": j + 1 == len(indices),
                "next_index": indices[j + 1] if j + 1 < len(indices) else None,
                "room_steps": stop - start,
                "round_boundaries": round_ends,
            }
    return groups, projected


def compute_coop_gae(
    episodes: Sequence[Sequence[Mapping[str, Any]]],
    *,
    mode: str = MODE_V1,
    gae_lambda: float = 0.95,
    gae_lambda_intra: float | None = None,
    opening_types: frozenset[int] = frozenset(),
    opening_gae_lambda: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-seat clock-projected GAE advantages and returns across rooms."""
    lam_intra = float(gae_lambda if gae_lambda_intra is None else gae_lambda_intra)
    lam_open = float(gae_lambda if opening_gae_lambda is None else opening_gae_lambda)
    adv_chunks: list[np.ndarray] = []
    ret_chunks: list[np.ndarray] = []

    for ep in episodes:
        n = len(ep)
        adv = np.zeros(n, dtype=np.float32)
        ret = np.zeros(n, dtype=np.float32)
        groups, projected = project_episode(ep, mode=mode)
        for indices in groups.values():
            gae = 0.0
            for idx in reversed(indices):
                p = projected[idx]
                val = float(ep[idx]["value"])
                next_idx = p["next_index"]
                next_val = 0.0 if p["done"] or next_idx is None else float(ep[next_idx]["value"])
                gamma = float(p["discount"])
                delta = float(p["reward"]) + gamma * next_val - val
                a_type = ep[idx].get("a_type")
                if a_type in opening_types:
                    lam = lam_open
                else:
                    lam = float(gae_lambda) if p["round_end"] else lam_intra
                gae = delta + gamma * lam * (0.0 if p["done"] else gae)
                adv[idx] = gae
                ret[idx] = gae + val
        adv_chunks.append(adv)
        ret_chunks.append(ret)

    if not adv_chunks:
        empty = torch.zeros(0, dtype=torch.float32)
        return empty, empty
    return (
        torch.from_numpy(np.concatenate(adv_chunks, axis=0)),
        torch.from_numpy(np.concatenate(ret_chunks, axis=0)),
    )


def normalize_advantages_stratified(
    advantages: torch.Tensor,
    modes: Sequence[str] | None = None,
    *,
    min_group_size: int = 32,
) -> torch.Tensor:
    """Normalize advantages per game mode (falling back to global stats for small groups)."""
    adv = advantages.detach().float().clone()
    n = int(adv.numel())
    if n <= 1:
        return adv
    global_mean = adv.mean()
    global_std = adv.std(unbiased=False).clamp_min(1e-6)
    if modes is None or len(modes) != n:
        return (adv - global_mean) / global_std

    by_mode: dict[str, list[int]] = {}
    for i, m in enumerate(modes):
        by_mode.setdefault(m, []).append(i)

    out = torch.empty_like(adv)
    for idxs in by_mode.values():
        idx_t = torch.tensor(idxs, dtype=torch.long, device=adv.device)
        vals = adv[idx_t]
        if len(idxs) >= min_group_size:
            m_std = vals.std(unbiased=False)
            if float(m_std.item()) > 1e-6:
                out[idx_t] = (vals - vals.mean()) / m_std
                continue
        out[idx_t] = (vals - global_mean) / global_std
    return out


def compute_policy_weights(
    modes: Sequence[str],
    victories: Sequence[bool],
    rounds_passed: Sequence[int],
    last_rounds: Sequence[int],
    *,
    hard_win_weight: float = 2.0,
    abyss_win_weight: float = 3.0,
    near_win_weight: float = 1.5,
) -> torch.Tensor:
    """Compute per-transition on-policy upweighting for Hard/Abyss wins and R14 near-wins."""
    out = np.ones(len(modes), dtype=np.float32)
    for i, (m, vic, rp, lr) in enumerate(zip(modes, victories, rounds_passed, last_rounds)):
        if m == "mode_multi_abyss":
            if vic:
                out[i] = float(abyss_win_weight)
            elif rp >= max(1, lr - 1):
                out[i] = float(near_win_weight)
        elif m == "mode_multi_hard":
            if vic:
                out[i] = float(hard_win_weight)
            elif rp >= max(1, lr - 1):
                out[i] = float(near_win_weight)
    return torch.from_numpy(out)
