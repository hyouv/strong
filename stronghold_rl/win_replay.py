"""Bounded winning-episode replay buffer and self-imitation updates for sparse-win co-op modes."""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .distributional import auxiliary_loss, two_hot_loss
from .model import StrongholdPolicyNet, amp_autocast

AUX_KEYS: tuple[str, ...] = ("aux_victory", "aux_rounds", "aux_boss_dmg", "aux_next_lp_loss")
REPLAY_TENSOR_KEYS: tuple[str, ...] = (
    "cat_ids",
    "cont_feats",
    "valid_mask",
    "a_type",
    "a_src",
    "a_tgt",
    "a_opt",
    "type_mask",
    "src_mask",
    "has_src",
    "band_mask",
    "has_band",
    "tgt_mask",
    "has_tgt",
    "opt_mask",
    "has_opt",
    "returns",
    *AUX_KEYS,
)


def _detach_clone(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone()
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, dict):
        return {k: _detach_clone(val) for k, val in v.items()}
    if isinstance(v, tuple):
        return tuple(_detach_clone(val) for val in v)
    if isinstance(v, list):
        return [_detach_clone(val) for val in v]
    return v


def _compact_row(row: Mapping[str, Any], ret_val: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in REPLAY_TENSOR_KEYS:
        if k in row and k != "returns":
            out[k] = _detach_clone(row[k])
    out["returns"] = float(ret_val)
    return out


class WinReplayBuffer:
    """FIFO ring buffer of winning (or optionally high-boss-damage) co-op episodes."""

    def __init__(
        self,
        capacity: int = 64,
        modes: Sequence[str] = ("mode_multi_hard", "mode_multi_abyss"),
        min_boss_damage: float | None = None,
        seed: int = 20261209,
    ) -> None:
        self.capacity = int(capacity)
        self.modes = tuple(modes)
        self.min_boss_damage = None if min_boss_damage is None else float(min_boss_damage)
        self.episodes: deque[list[dict[str, Any]]] = deque(maxlen=self.capacity)
        self.rng = random.Random(int(seed))
        self.total_added = 0
        self._dirty = False

    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def num_transitions(self) -> int:
        return sum(len(ep) for ep in self.episodes)

    @property
    def dirty(self) -> bool:
        return self._dirty

    def qualifies(self, result: Mapping[str, Any]) -> bool:
        if result.get("mode") not in self.modes:
            return False
        if result.get("victory"):
            return True
        if self.min_boss_damage is not None:
            dmg = float(result.get("boss_damage_ratio") or 0.0)
            if dmg >= self.min_boss_damage:
                return True
        return False

    def extract_qualified(
        self,
        episodes: Sequence[Sequence[Mapping[str, Any]]],
        results: Sequence[Mapping[str, Any]],
        returns: Sequence[float] | torch.Tensor,
    ) -> list[list[dict[str, Any]]]:
        if len(episodes) != len(results):
            raise ValueError("WinReplayBuffer episode/result length mismatch")
        rets = returns.detach().cpu().tolist() if isinstance(returns, torch.Tensor) else list(returns)
        extracted: list[list[dict[str, Any]]] = []
        cursor = 0
        for ep, res in zip(episodes, results):
            n = len(ep)
            ep_rets = rets[cursor : cursor + n]
            cursor += n
            if self.qualifies(res) and n > 0:
                extracted.append([_compact_row(row, float(ep_rets[i])) for i, row in enumerate(ep)])
        return extracted

    def add_extracted(self, extracted_episodes: Sequence[list[dict[str, Any]]]) -> int:
        added = 0
        for ep in extracted_episodes:
            if ep:
                self.episodes.append(ep)
                added += 1
        self.total_added += added
        if added > 0:
            self._dirty = True
        return added

    def sample(self, batch_size: int) -> list[dict[str, Any]]:
        all_rows = [row for ep in self.episodes for row in ep]
        if not all_rows:
            return []
        n = int(batch_size)
        if len(all_rows) >= n:
            return self.rng.sample(all_rows, n)
        return [self.rng.choice(all_rows) for _ in range(n)]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save(
            {
                "capacity": self.capacity,
                "modes": self.modes,
                "min_boss_damage": self.min_boss_damage,
                "total_added": self.total_added,
                "episodes": list(self.episodes),
            },
            tmp,
        )
        tmp.replace(p)
        self._dirty = False

    def load(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        payload = torch.load(p, map_location="cpu", weights_only=False)
        raw_eps = payload.get("episodes", [])
        self.episodes = deque(([_detach_clone(r) for r in ep] for ep in raw_eps), maxlen=self.capacity)
        self.total_added = int(payload.get("total_added", len(self.episodes)))
        self._dirty = False
        return True


def _collate_replay_rows(rows: Sequence[Mapping[str, Any]], device: torch.device | str) -> dict[str, torch.Tensor]:
    """Collate variable-width coop/solo replay rows into a padded tensor batch."""
    max_seq = max(int(r["cat_ids"].shape[0]) for r in rows)
    max_ptr = max(int(r["src_mask"].shape[0]) for r in rows)
    is_coop = max_seq >= 5 * max_ptr and max_seq % 5 == 0
    if is_coop:
        target_n = max(max_ptr, max_seq // 5)
        target_seq = 5 * target_n
    else:
        target_n = max(max_ptr, max_seq)
        target_seq = target_n

    def _pad_obs(t: torch.Tensor, pad_val: float | int | bool) -> torch.Tensor:
        seq = int(t.shape[0])
        if seq == target_seq:
            return t
        if is_coop:
            cur_n = seq // 5
            blocks = t.reshape(5, cur_n, *t.shape[1:])
            out = t.new_full((5, target_n, *t.shape[1:]), pad_val)
            out[:, :cur_n] = blocks
            return out.reshape(target_seq, *t.shape[1:])
        out = t.new_full((target_seq, *t.shape[1:]), pad_val)
        out[:seq] = t
        return out

    def _pad_mask(t: torch.Tensor) -> torch.Tensor:
        cur = int(t.shape[0])
        if cur == target_n:
            return t
        out = torch.zeros(target_n, dtype=torch.bool)
        out[:cur] = t
        return out

    batch: dict[str, torch.Tensor] = {
        "cat_ids": torch.stack([_pad_obs(r["cat_ids"], 0) for r in rows]).to(device, non_blocking=True),
        "cont_feats": torch.stack([_pad_obs(r["cont_feats"], 0.0) for r in rows]).to(device, non_blocking=True),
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
        "returns": torch.tensor([float(r["returns"]) for r in rows], dtype=torch.float32, device=device),
    }
    if all(k in rows[0] for k in AUX_KEYS):
        for k in AUX_KEYS:
            batch[k] = torch.tensor([float(r[k]) for r in rows], dtype=torch.float32, device=device)
    return batch


def replay_update(
    model: StrongholdPolicyNet,
    optimizer: torch.optim.Optimizer,
    replay_buffer: WinReplayBuffer,
    *,
    batch_size: int = 512,
    minibatch_size: int = 256,
    steps: int = 2,
    coef: float = 0.25,
    vf_coef: float = 0.5,
    aux_coef: float = 0.25,
    grad_clip: float = 0.5,
    min_episodes: int = 1,
    amp_bf16: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Run bounded self-imitation (BC/NLL + value + aux) steps on winning trajectories."""
    info: dict[str, float] = {
        "replay_buffer_episodes": float(len(replay_buffer)),
        "replay_buffer_transitions": float(replay_buffer.num_transitions),
        "replay_total_added": float(replay_buffer.total_added),
        "replay_steps": 0.0,
    }
    if coef <= 0.0 or steps <= 0 or len(replay_buffer) < min_episodes or replay_buffer.num_transitions == 0:
        return info

    value_bins = getattr(model, "value_bins", None)
    model.train()
    micro = max(1, min(int(minibatch_size), int(batch_size)))
    losses: list[float] = []
    nlls: list[float] = []

    for _ in range(int(steps)):
        rows = replay_buffer.sample(batch_size)
        n = len(rows)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_nll = 0.0
        for offset in range(0, n, micro):
            subrows = rows[offset : offset + micro]
            mb = _collate_replay_rows(subrows, device)
            weight = len(subrows) / float(n)
            with amp_autocast(device, amp_bf16):
                out = model.evaluate_batch(mb)
            nll = out["bc_loss"].mean()
            if "value_logits" in out and value_bins is not None:
                vloss = two_hot_loss(out["value_logits"], mb["returns"], value_bins)
            else:
                vloss = torch.nn.functional.mse_loss(out["value"], mb["returns"])
            total = nll + float(vf_coef) * vloss
            if aux_coef > 0.0 and "aux_raw" in out and "aux_victory" in mb:
                aloss, _ = auxiliary_loss(out["aux_raw"], mb)
                total = total + float(aux_coef) * aloss
            scaled = float(coef) * total
            if not math.isfinite(float(scaled.item())):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("Nonfinite win-replay loss")
            (scaled * weight).backward()
            step_loss += float(total.item()) * weight
            step_nll += float(nll.item()) * weight
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(grad_clip))
        optimizer.step()
        losses.append(step_loss)
        nlls.append(step_nll)

    optimizer.zero_grad(set_to_none=True)
    info.update(
        replay_steps=float(len(losses)),
        replay_loss=float(np.mean(losses)),
        replay_nll=float(np.mean(nlls)),
    )
    return info
