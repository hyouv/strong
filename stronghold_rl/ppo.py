"""Masked PPO fine-tuning loop for solo Stronghold Protocol (act3autochess@V3_1).

Features:
- Batched GPU rollout inference across parallel RoomPool workers (`act_batch`)
- Post-rollout batched BC reference log-prob evaluation (eliminates per-step ref forward calls)
- Optional Critic warm-up phase (calibrates `value_head` to shaped rewards while keeping BC policy frozen)
- Non-negative BC KL anchor + `target_kl` early stopping to prevent 4-step autoregressive policy drift
- Periodic held-out evaluation and best/periodic checkpoint saving
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from stronghold_sim import RoomPool, SOLO_TIER1_MODES, parse_solo_modes

from .bc import (
    describe_device,
    evaluate_policy_solo,
    load_checkpoint,
    pick_force_unblock_action,
    resolve_device,
    save_checkpoint,
)
from .catalog import GameCatalog, get_catalog
from .codec import TYPE_BAND, TYPE_BAND_SKIP, TYPE_BOND_GROUP, encode_frame
from .distributional import auxiliary_loss, two_hot_loss
from .model import PolicyConfig, StepMasks, StrongholdPolicyNet, amp_autocast, resolve_amp_dtype
from .rollout import (
    LP_LOSS_MODES,
    STRATEGIC_ACTION_TYPES,
    AsyncActorPool,
    active_boss_id,
    mask_opening_diversity,
    prep_state_signature,
)

OPENING_ACTION_TYPES: frozenset[int] = frozenset(
    {
        TYPE_BOND_GROUP,
        TYPE_BAND,
        TYPE_BAND_SKIP,
    }
)


# (distribution key, legal-mask key, active-flag key) for each autoregressive head of `evaluate_batch`.
DISTILL_HEADS: tuple[tuple[str, str, str | None], ...] = (
    ("dist_type", "type_mask", None),
    ("dist_src", "src_mask", "has_src"),
    ("dist_band", "band_mask", "has_band"),
    ("dist_tgt", "tgt_mask", "has_tgt"),
    ("dist_opt", "opt_mask", "has_opt"),
)


@dataclass
class PPOConfig:
    gamma: float = 0.995
    gamma_intra: float | None = None  # if set (e.g. 1.0), discount by gamma_intra within a round and gamma_round across combat boundaries
    gamma_round: float = 0.97
    gae_lambda: float = 0.95
    gae_lambda_intra: float | None = None  # if set (e.g. 1.0), apply gae_lambda only at round boundaries so long PREP phases don't decay credit
    opening_mc_adv: bool = False      # use exact round-discounted MC return/advantage on Round-0 opening steps with separate normalization
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    strategic_ent_mult: float = 1.0   # extra entropy weight on macro-strategic steps (band/bond/SP/choice)
    strategic_ent_coef: float = 0.0   # decoupled entropy bonus over strategic transitions only (prevents PREP dilution)
    band_diversity_coef: float = 0.0  # KL(legal-uniform marginal || mean opening policy); 0 disables
    src_ent_weight: float = 0.5       # weight of step-2 source-pointer entropy on non-strategic steps
    tgt_ent_weight: float = 0.15      # weight of step-3 target-pointer entropy (prevents 36-tile MOVE entropy hacking)
    opt_ent_weight: float = 0.15      # weight of step-4 facing/replace-slot entropy on non-strategic steps
    kl_coef: float = 0.05             # anchor penalty to frozen BC reference policy (0 disables)
    target_kl: float = 0.05           # early-stop remaining PPO epochs when approx_kl exceeds this (0 disables)
    lr: float = 3e-5                  # gentle actor+backbone LR for 4-step autoregressive fine-tuning
    critic_lr: float = 2e-4           # faster LR during critic-only warm-up (also upper cap for joint critic LR)
    critic_lr_mult: float = 1.0       # decoupled Critic (value_head) LR multiplier relative to lr in joint PPO updates
    critic_lr_min: float = 0.0        # decoupled Critic (value_head) LR floor during cosine LR decay
    critic_warmup_updates: int = 3    # calibrate value_head before updating actor from BC
    grad_clip: float = 0.5
    ppo_epochs: int = 2
    minibatch_size: int = 512
    ref_eval_batch_size: int = 1024
    amp_bf16: bool = False            # enable CUDA bfloat16 autocast (keeps logits/losses/master weights in fp32)
    max_prep_steps_per_round: int = 80
    # Reward shaping (solo curriculum)
    step_penalty: float = -0.0005
    prep_timeout_penalty: float = 0.0   # extra penalty (once per round) when hitting max_prep_steps_per_round
    repeat_state_penalty: float = 0.0   # extra penalty each time a PREP action returns to a previously visited state
    round_survive_bonus: float = 0.06
    lp_loss_penalty: float = -0.025
    lp_loss_mode: str = "absolute"      # "absolute" (raw LP lost) or "fraction" (LP lost / initial band LP)
    victory_reward: float = 1.0
    defeat_reward: float = -1.0
    hidden_clear_bonus: float = 0.0   # extra reward when clearing Hidden Core (round 15)
    boss_dmg_defeat_bonus: float = 0.0  # shaped terminal credit on defeat: +bonus * boss_dmg_ratio (R14 boss HP dealt)
    # Opening diversity exploration (training-only legal-mask filtering; never applied in eval)
    ban_bands: tuple[str, ...] = ()
    ban_band_prob: float = 0.0
    tier1_ban_bands: tuple[str, ...] = ("band_weakness",)  # mandatory for L1-4 training, including replay mix
    ban_bond_groups: tuple[str, ...] = ()
    ban_bond_group_prob: float = 0.0
    # Policy distillation. Rows whose active boss == distill_teacher_boss are distilled from the teacher model;
    # every other row is distilled from the frozen reference (initial) model, i.e. self-distillation.
    distill_coef: float = 0.0          # 0 disables distillation entirely (recipe unchanged)
    distill_self_coef: float = -1.0    # coefficient for the self-distillation group (<0 reuses distill_coef)
    distill_teacher_boss: str = ""     # empty routes every row to the self reference
    # Representation & co-op stability extensions (disabled by default for solo parity)
    aux_coef: float = 0.0              # multi-task auxiliary head weight (requires aux_* keys in rollout)
    ref_huber_delta: float = 0.0       # >0 enables Huber KL anchor against ref_log_prob instead of L2


@dataclass
class _Transition:
    cat_ids: torch.Tensor
    cont_feats: torch.Tensor
    valid_mask: torch.Tensor
    a_type: int
    a_src: int
    a_tgt: int
    a_opt: int
    masks: StepMasks
    old_log_prob: float
    value: float
    reward: float = 0.0
    done: bool = False
    round_end: bool = False
    is_strategic: bool = False
    boss_id: str | None = None


def _schedule_linear(start: float, end: float, progress: float) -> float:
    p = max(0.0, min(1.0, float(progress)))
    return float(start) + (float(end) - float(start)) * p


def _schedule_cosine(start: float, end: float, progress: float) -> float:
    p = max(0.0, min(1.0, float(progress)))
    return float(end) + 0.5 * (float(start) - float(end)) * (1.0 + math.cos(math.pi * p))


def compute_critic_ppo_lr(
    actor_lr: float,
    *,
    critic_lr_mult: float = 1.0,
    critic_lr_min: float = 0.0,
    critic_lr_cap: float = 0.0,
) -> float:
    """Compute decoupled Critic (value_head) LR for joint PPO updates."""
    scaled = float(actor_lr) * float(critic_lr_mult)
    if critic_lr_cap > 0.0:
        scaled = min(scaled, max(float(critic_lr_cap), float(actor_lr)))
    target = max(scaled, float(critic_lr_min))
    return max(float(actor_lr), target) if critic_lr_mult >= 1.0 else target


def _critic_parameters(model: StrongholdPolicyNet) -> list[nn.Parameter]:
    """Return Critic parameters for either CoopPolicy (centralized critic) or solo StrongholdPolicyNet."""
    if hasattr(model, "critic_head") and hasattr(model, "critic_encoder"):
        prefixes = ("critic_encoder.", "critic_own_proj.", "critic_team_proj.", "critic_head.")
        return [p for name, p in model.named_parameters() if name.startswith(prefixes)]
    return list(model.value_head.parameters())


def build_ppo_optimizer(
    model: StrongholdPolicyNet,
    *,
    lr: float,
    critic_lr: float,
    weight_decay: float = 1e-4,
) -> torch.optim.AdamW:
    """Build AdamW with disjoint `actor` (backbone + policy heads) and `critic` groups."""
    critic_params = _critic_parameters(model)
    critic_ids = {id(p) for p in critic_params}
    actor_params = [p for p in model.parameters() if id(p) not in critic_ids]
    if not critic_params or not actor_params:
        raise RuntimeError("Model must expose non-empty actor and critic parameter sets")
    param_groups = [
        {"name": "actor", "params": actor_params, "lr": float(lr)},
        {"name": "critic", "params": critic_params, "lr": float(critic_lr)},
    ]
    return torch.optim.AdamW(param_groups, lr=float(lr), weight_decay=float(weight_decay))


def set_ppo_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    *,
    actor_lr: float,
    critic_lr: float,
) -> None:
    """Update per-group learning rates on a PPO optimizer."""
    for pg in optimizer.param_groups:
        if pg.get("name") == "critic":
            pg["lr"] = float(critic_lr)
        else:
            pg["lr"] = float(actor_lr)


def build_curriculum_episode_modes(
    num_episodes: int,
    target_modes: Sequence[str],
    mix_modes: Sequence[str] = (),
    mix_ratio: float = 0.0,
    *,
    mix_offset: int = 0,
    target_offset: int = 0,
) -> list[str]:
    """Build an interleaved per-episode mode list mixing `mix_ratio` anchor modes into `target_modes`.

    Passing cumulative `mix_offset` / `target_offset` across updates guarantees exact uniform
    coverage of every mode even when `n_mix < len(mix_modes)` or `n_tgt % len(target_modes) != 0`.
    """
    if not mix_modes or mix_ratio <= 0.0:
        return [target_modes[(target_offset + i) % len(target_modes)] for i in range(num_episodes)]
    n_mix = min(num_episodes, max(0, int(round(num_episodes * min(1.0, mix_ratio)))))
    n_tgt = num_episodes - n_mix
    out: list[str] = []
    mi = 0
    ti = 0
    for i in range(num_episodes):
        # Bresenham-style even interleaving
        want_mix = n_mix > 0 and ((i + 1) * n_mix // num_episodes) > (i * n_mix // num_episodes)
        if want_mix and mi < n_mix:
            out.append(mix_modes[(mix_offset + mi) % len(mix_modes)])
            mi += 1
        elif ti < n_tgt:
            out.append(target_modes[(target_offset + ti) % len(target_modes)])
            ti += 1
        else:
            out.append(mix_modes[(mix_offset + mi) % len(mix_modes)])
            mi += 1
    return out


def parse_id_list(spec: str) -> tuple[str, ...]:
    """Parse a comma-separated list of entity/band/bond IDs into a deduplicated tuple."""
    raw = spec.strip()
    if not raw:
        return ()
    return tuple(dict.fromkeys(tok.strip() for tok in raw.split(",") if tok.strip()))


def parse_boss_weights(spec: str) -> dict[str, float]:
    """Parse prioritized boss multipliers like 'boss_17:3,boss_4:2,boss_12:2'."""
    raw = spec.strip()
    if not raw:
        return {}
    out: dict[str, float] = {}
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --boss-weights entry {tok!r} (expected bossId:multiplier)")
        bid, w_str = tok.split(":", 1)
        bid = bid.strip()
        w = float(w_str.strip())
        if not bid or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid --boss-weights entry {tok!r} (multiplier must be >= 0)")
        out[bid] = w
    return out


def build_curriculum_episode_bosses(
    episode_modes: Sequence[str],
    target_modes: Sequence[str],
    boss_weight_multipliers: Mapping[str, float],
    catalog: GameCatalog,
    *,
    rng_seed: int = 0,
) -> list[str | None]:
    """Sample per-episode bossId overrides for target-mode episodes using weighted boss multipliers.

    Non-target (replay mix) episodes receive None so they keep natural RNG boss draws.
    """
    if not boss_weight_multipliers:
        return [None] * len(episode_modes)
    target_set = set(target_modes)
    valid_target_bosses: set[str] = set()
    for m in target_set:
        for bid, _ in catalog.mode_boss_weights.get(m, ()):
            valid_target_bosses.add(bid)
    unknown = sorted(set(boss_weight_multipliers.keys()) - valid_target_bosses)
    if unknown:
        raise ValueError(f"Unknown bossId(s) in --boss-weights for modes {sorted(target_set)}: {unknown}")

    rng = random.Random(rng_seed)
    out: list[str | None] = []
    for m in episode_modes:
        if m not in target_set:
            out.append(None)
            continue
        pairs = catalog.mode_boss_weights.get(m, ())
        if not pairs:
            out.append(None)
            continue
        bids = [bid for bid, _ in pairs]
        weights = [base_w * float(boss_weight_multipliers.get(bid, 1.0)) for bid, base_w in pairs]
        if sum(weights) <= 0.0:
            raise ValueError(f"All boss weights are zero for mode {m!r} under {boss_weight_multipliers}")
        out.append(rng.choices(bids, weights=weights, k=1)[0])
    return out


@torch.no_grad()
def _compute_ref_log_probs_batched(
    ref_model: StrongholdPolicyNet,
    batch: dict[str, torch.Tensor],
    *,
    chunk_size: int = 1024,
    device: torch.device | str = "cpu",
    amp_bf16: bool = False,
) -> torch.Tensor:
    """Evaluate frozen BC reference policy log_probs in large GPU minibatches."""
    ref_model.eval()
    n = int(batch["a_type"].shape[0])
    out_chunks: list[torch.Tensor] = []
    keys = (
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
    )
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        mb = {k: batch[k][start:end].to(device, non_blocking=True) for k in keys}
        with amp_autocast(device, amp_bf16):
            lp = ref_model.evaluate_batch(mb)["log_prob"].detach().cpu()
        out_chunks.append(lp)
    return torch.cat(out_chunks, dim=0)


_REFERENCE_KEYS = (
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
)


@torch.no_grad()
def _compute_reference_policy(
    self_model: StrongholdPolicyNet,
    teacher_model: StrongholdPolicyNet,
    is_teacher: torch.Tensor,
    batch: dict[str, torch.Tensor],
    *,
    chunk_size: int = 1024,
    device: torch.device | str = "cpu",
    amp_bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-row reference policy: `teacher_model` on `is_teacher` rows, `self_model` on all others.

    Both models score the *student's* realized action prefix with the rollout's legal masks, so the returned
    sampled-action log-probs (`[N]`) and full per-head log-distributions (`ref_dist_*`, `[N, K]`) are directly
    comparable with `StrongholdPolicyNet.evaluate_batch(..., return_dists=True)` of the student.
    """
    n = int(batch["a_type"].shape[0])
    ref_lp = torch.zeros(n, dtype=torch.float32)
    ref_dists = {
        "ref_" + dk: torch.zeros(batch[mk].shape, dtype=torch.float32) for dk, mk, _ in DISTILL_HEADS
    }
    for model, rows in ((teacher_model, is_teacher.nonzero().flatten()), (self_model, (~is_teacher).nonzero().flatten())):
        if rows.numel() == 0:
            continue
        model.eval()
        for start in range(0, rows.numel(), chunk_size):
            idx = rows[start : start + chunk_size]
            mb = {k: batch[k][idx].to(device, non_blocking=True) for k in _REFERENCE_KEYS}
            with amp_autocast(device, amp_bf16):
                out = model.evaluate_batch(mb, return_dists=True)
            ref_lp[idx] = out["log_prob"].detach().float().cpu()
            for dk, _, _ in DISTILL_HEADS:
                ref_dists["ref_" + dk][idx] = out[dk].detach().float().cpu()
    return ref_lp, ref_dists


def distillation_kl(student_out: Mapping[str, torch.Tensor], mb: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Per-row forward KL(reference || student) summed over the autoregressive heads (`[B]`).

    Every head is conditioned on the realized action prefix of the rollout; only legal options contribute and
    heads that are inactive for a row (no source / target / sub-option) contribute exactly zero.
    """
    total: torch.Tensor | None = None
    for dk, mk, ak in DISTILL_HEADS:
        lp_student = student_out[dk].float()
        lp_ref = mb["ref_" + dk].float()
        legal = mb[mk]
        terms = torch.where(legal, lp_ref.exp() * (lp_ref - lp_student), torch.zeros_like(lp_student)).sum(dim=-1)
        if ak is not None:
            terms = terms * mb[ak].to(terms.dtype)
        total = terms if total is None else total + terms
    assert total is not None
    return total


def _finalize_ppo_batch(
    all_episodes: list[list[dict[str, Any]]],
    *,
    cfg: PPOConfig,
    ref_model: StrongholdPolicyNet | None,
    device: torch.device | str,
    teacher_model: StrongholdPolicyNet | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    """Compute GAE advantages/returns, stack rollout tensors, and evaluate frozen BC ref log-probs."""
    flat: list[dict[str, Any]] = []
    adv_list: list[float] = []
    ret_list: list[float] = []

    for ep in all_episodes:
        gae = 0.0
        mc_ret = 0.0
        ep_adv = [0.0] * len(ep)
        ep_ret = [0.0] * len(ep)
        for i in range(len(ep) - 1, -1, -1):
            tr = ep[i]
            done = bool(tr["done"])
            val = float(tr["value"])
            rew = float(tr["reward"])
            next_val = 0.0 if (i == len(ep) - 1 or done) else float(ep[i + 1]["value"])
            non_term = 0.0 if done else 1.0
            is_round_end = bool(tr.get("round_end"))
            if cfg.gamma_intra is not None:
                step_gamma = cfg.gamma_round if is_round_end else cfg.gamma_intra
            else:
                step_gamma = cfg.gamma
            if cfg.gae_lambda_intra is not None:
                step_lambda = cfg.gae_lambda if is_round_end else cfg.gae_lambda_intra
            else:
                step_lambda = cfg.gae_lambda
            delta = rew + step_gamma * next_val * non_term - val
            gae = delta + step_gamma * step_lambda * non_term * gae
            mc_ret = rew + step_gamma * non_term * mc_ret
            if cfg.opening_mc_adv and int(tr["a_type"]) in OPENING_ACTION_TYPES:
                ep_adv[i] = mc_ret - val
                ep_ret[i] = mc_ret
            else:
                ep_adv[i] = gae
                ep_ret[i] = gae + val
        flat.extend(ep)
        adv_list.extend(ep_adv)
        ret_list.extend(ep_ret)

    a_type_tensor = torch.tensor([t["a_type"] for t in flat], dtype=torch.long)
    advantages = torch.tensor(adv_list, dtype=torch.float32)
    if advantages.numel() > 1:
        if cfg.opening_mc_adv:
            open_mask = (
                (a_type_tensor == TYPE_BOND_GROUP)
                | (a_type_tensor == TYPE_BAND)
                | (a_type_tensor == TYPE_BAND_SKIP)
            )
            n_open = int(open_mask.sum().item())
            n_other = int((~open_mask).sum().item())
            if n_open >= 2 and n_other >= 2:
                norm_adv = advantages.clone()
                for mask in (open_mask, ~open_mask):
                    grp = advantages[mask]
                    std = grp.std()
                    if float(std.item()) > 1e-6:
                        norm_adv[mask] = (grp - grp.mean()) / (std + 1e-8)
                    else:
                        norm_adv[mask] = grp - grp.mean()
                advantages = norm_adv
            else:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    old_log_prob = torch.tensor([t["old_log_prob"] for t in flat], dtype=torch.float32)
    values = torch.tensor([float(t["value"]) for t in flat], dtype=torch.float32)
    batch: dict[str, torch.Tensor] = {
        "cat_ids": torch.stack([t["cat_ids"] for t in flat]),
        "cont_feats": torch.stack([t["cont_feats"] for t in flat]),
        "valid_mask": torch.stack([t["valid_mask"] for t in flat]),
        "a_type": a_type_tensor,
        "a_src": torch.tensor([t["a_src"] for t in flat], dtype=torch.long),
        "a_tgt": torch.tensor([t["a_tgt"] for t in flat], dtype=torch.long),
        "a_opt": torch.tensor([t["a_opt"] for t in flat], dtype=torch.long),
        "type_mask": torch.stack([t["type_mask"] for t in flat]),
        "src_mask": torch.stack([t["src_mask"] for t in flat]),
        "has_src": torch.tensor([t["has_src"] for t in flat], dtype=torch.bool),
        "band_mask": torch.stack([t["band_mask"] for t in flat]),
        "has_band": torch.tensor([t["has_band"] for t in flat], dtype=torch.bool),
        "tgt_mask": torch.stack([t["tgt_mask"] for t in flat]),
        "has_tgt": torch.tensor([t["has_tgt"] for t in flat], dtype=torch.bool),
        "opt_mask": torch.stack([t["opt_mask"] for t in flat]),
        "has_opt": torch.tensor([t["has_opt"] for t in flat], dtype=torch.bool),
        "is_strategic": torch.tensor([bool(t.get("is_strategic", False)) for t in flat], dtype=torch.bool),
        "old_log_prob": old_log_prob,
        "values": values,
        "advantages": advantages,
        "returns": torch.tensor(ret_list, dtype=torch.float32),
    }

    if cfg.distill_coef > 0.0 and ref_model is not None and teacher_model is not None:
        # Distillation: teacher rows (active boss == teacher_boss) follow the specialist, every other row follows
        # the frozen initial policy. The sampled-action anchor (`ref_log_prob`) uses the same per-row reference.
        teacher_boss = cfg.distill_teacher_boss
        batch["is_teacher"] = torch.tensor(
            [bool(teacher_boss) and t.get("boss_id") == teacher_boss for t in flat], dtype=torch.bool
        )
        batch["ref_log_prob"], ref_dists = _compute_reference_policy(
            ref_model,
            teacher_model,
            batch["is_teacher"],
            batch,
            chunk_size=cfg.ref_eval_batch_size,
            device=device,
            amp_bf16=cfg.amp_bf16,
        )
        batch.update(ref_dists)
    elif ref_model is not None and cfg.kl_coef > 0:
        batch["ref_log_prob"] = _compute_ref_log_probs_batched(
            ref_model,
            batch,
            chunk_size=cfg.ref_eval_batch_size,
            device=device,
            amp_bf16=cfg.amp_bf16,
        )
    else:
        batch["ref_log_prob"] = old_log_prob.clone()

    return batch, len(flat)


def collect_ppo_rollouts(
    model: StrongholdPolicyNet,
    *,
    ref_model: StrongholdPolicyNet | None = None,
    teacher_model: StrongholdPolicyNet | None = None,
    num_episodes: int = 8,
    modes: Sequence[str] = SOLO_TIER1_MODES,
    episode_modes: Sequence[str] | None = None,
    episode_bosses: Sequence[str | None] | None = None,
    seed_start: int = 20000,
    num_workers: int = 8,
    ppo_cfg: PPOConfig | None = None,
    device: torch.device | str = "cpu",
    catalog: GameCatalog | None = None,
    pool: AsyncActorPool | None = None,
    use_async_pool: bool = True,
    min_batch: int = 0,
    batch_timeout_ms: float = 2.0,
    sampling_temperature: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run parallel solo rollouts via AsyncActorPool (or sync RoomPool fallback) + batched GPU inference."""
    cfg = ppo_cfg if ppo_cfg is not None else PPOConfig()
    if cfg.lp_loss_mode not in LP_LOSS_MODES:
        raise ValueError(f"lp_loss_mode must be one of {LP_LOSS_MODES}, got {cfg.lp_loss_mode!r}")
    cat = catalog if catalog is not None else get_catalog()
    model.eval()
    if ref_model is not None:
        ref_model.eval()
    if teacher_model is not None:
        teacher_model.eval()

    t0 = time.perf_counter()
    n_workers = max(1, min(num_workers, num_episodes))

    ban_band_idxs: list[int] = []
    for bid in cfg.ban_bands:
        if bid not in cat.band_to_idx:
            raise ValueError(f"Unknown bandId in ban_bands: {bid!r}")
        ban_band_idxs.append(cat.band_to_idx[bid])
    for bid in cfg.ban_bond_groups:
        if bid not in cat.bond_to_idx:
            raise ValueError(f"Unknown bondId in ban_bond_groups: {bid!r}")
    tier1_ban_idxs: list[int] = []
    for bid in cfg.tier1_ban_bands:
        if bid not in cat.band_to_idx:
            raise ValueError(f"Unknown bandId in tier1_ban_bands: {bid!r}")
        tier1_ban_idxs.append(cat.band_to_idx[bid])
    mode_ban_band_idxs = {mode: tuple(tier1_ban_idxs) for mode in SOLO_TIER1_MODES} if tier1_ban_idxs else {}

    if pool is not None or (use_async_pool and n_workers >= 2):
        def _run_with_pool(active_pool: AsyncActorPool) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
            return active_pool.collect_ppo_episodes(
                model,
                num_episodes=num_episodes,
                modes=modes,
                episode_modes=episode_modes,
                episode_bosses=episode_bosses,
                seed_start=seed_start,
                step_penalty=cfg.step_penalty,
                round_survive_bonus=cfg.round_survive_bonus,
                lp_loss_penalty=cfg.lp_loss_penalty,
                lp_loss_mode=cfg.lp_loss_mode,
                victory_reward=cfg.victory_reward,
                defeat_reward=cfg.defeat_reward,
                hidden_clear_bonus=cfg.hidden_clear_bonus,
                boss_dmg_defeat_bonus=cfg.boss_dmg_defeat_bonus,
                prep_timeout_penalty=cfg.prep_timeout_penalty,
                repeat_state_penalty=cfg.repeat_state_penalty,
                ban_band_idxs=tuple(ban_band_idxs),
                ban_band_prob=cfg.ban_band_prob,
                ban_bond_ids=cfg.ban_bond_groups,
                ban_bond_prob=cfg.ban_bond_group_prob,
                mode_ban_band_idxs=mode_ban_band_idxs,
                max_prep_steps_per_round=cfg.max_prep_steps_per_round,
                sampling_temperature=sampling_temperature,
                min_batch=min_batch if min_batch > 0 else None,
                batch_timeout_ms=batch_timeout_ms,
                device=device,
                amp_bf16=cfg.amp_bf16,
            )

        if pool is not None:
            ep_dicts, ep_stats = _run_with_pool(pool)
        else:
            with AsyncActorPool(
                num_workers=n_workers,
                min_batch=min_batch,
                batch_timeout_ms=batch_timeout_ms,
            ) as tmp_pool:
                ep_dicts, ep_stats = _run_with_pool(tmp_pool)

        batch, n_trans = _finalize_ppo_batch(
            ep_dicts, cfg=cfg, ref_model=ref_model, device=device, teacher_model=teacher_model
        )
        ep_stats["transitions"] = n_trans
        ep_stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return batch, ep_stats

    all_episodes: list[list[_Transition]] = []
    wins = 0
    hidden_clears = 0
    rounds_passed: list[int] = []
    forced_readies = 0
    repeat_states = 0
    mode_sched = episode_modes if episode_modes else modes

    with RoomPool(num_workers=n_workers) as sync_pool:
        next_ep = 0
        active_frames: dict[int, dict[str, Any]] = {}
        ep_buf: dict[int, list[_Transition]] = {}
        ep_prev_round: dict[int, int] = {}
        ep_prev_lp: dict[int, int] = {}
        ep_initial_lp: dict[int, int] = {}
        ep_prep_steps: dict[int, int] = {}
        ep_seen_sigs: dict[int, dict[tuple[Any, ...], int]] = {}
        ep_timeout_penalized: dict[int, bool] = {}
        ep_ban_bands: dict[int, frozenset[int]] = {}
        ep_ban_bonds: dict[int, frozenset[str]] = {}

        def _sample_ep_bans(ep_idx: int) -> tuple[frozenset[int], frozenset[str]]:
            if not ((ban_band_idxs and cfg.ban_band_prob > 0.0) or (cfg.ban_bond_groups and cfg.ban_bond_group_prob > 0.0)):
                return frozenset(), frozenset()
            ep_rng = random.Random(((seed_start + ep_idx) ^ 0x51A7BEEF) + ep_idx * 131)
            b_bands = frozenset(ban_band_idxs) if (ban_band_idxs and ep_rng.random() < cfg.ban_band_prob) else frozenset()
            b_bonds = (
                frozenset(cfg.ban_bond_groups)
                if (cfg.ban_bond_groups and ep_rng.random() < cfg.ban_bond_group_prob)
                else frozenset()
            )
            return b_bands, b_bonds

        def _spawn_cmd(ep_idx: int) -> dict[str, Any]:
            cmd: dict[str, Any] = {
                "op": "reset",
                "seed": seed_start + ep_idx,
                "modeId": mode_sched[ep_idx % len(mode_sched)],
                "policy_version": 0,
                "compact": cfg.boss_dmg_defeat_bonus != 0.0,
            }
            if episode_bosses:
                bid = episode_bosses[ep_idx % len(episode_bosses)]
                if bid:
                    cmd["bossId"] = bid
            return cmd

        init_cmds = {}
        for w in range(n_workers):
            init_cmds[w] = _spawn_cmd(next_ep)
            ep_buf[w] = []
            ep_prev_round[w] = -1
            ep_prev_lp[w] = -1
            ep_initial_lp[w] = 0
            ep_prep_steps[w] = 0
            ep_seen_sigs[w] = {}
            ep_timeout_penalized[w] = False
            ep_ban_bands[w], ep_ban_bonds[w] = _sample_ep_bans(next_ep)
            next_ep += 1
        active_frames = sync_pool.exchange(init_cmds)

        while active_frames:
            step_cmds: dict[int, dict[str, Any]] = {}
            batch_workers: list[int] = []
            batch_frames: list[dict[str, Any]] = []
            batch_encs: list[Any] = []

            for w, frame in active_frames.items():
                rnd = int(frame["pub"].get("round") or 0)
                lp = int(frame["own"].get("lp") or 0)
                if ep_initial_lp[w] <= 0 and lp > 0:
                    ep_initial_lp[w] = lp

                if ep_buf[w] and ep_prev_round[w] >= 0 and rnd > ep_prev_round[w]:
                    r_delta = rnd - ep_prev_round[w]
                    raw_lp_lost = max(0, ep_prev_lp[w] - lp)
                    lp_term = (
                        float(raw_lp_lost) / float(ep_initial_lp[w])
                        if (cfg.lp_loss_mode == "fraction" and ep_initial_lp[w] > 0)
                        else float(raw_lp_lost)
                    )
                    ep_buf[w][-1].reward += cfg.round_survive_bonus * r_delta + cfg.lp_loss_penalty * lp_term
                    ep_buf[w][-1].round_end = True
                    ep_prep_steps[w] = 0
                    ep_seen_sigs[w].clear()
                    ep_timeout_penalized[w] = False
                elif rnd != ep_prev_round[w]:
                    ep_prep_steps[w] = 0
                    ep_seen_sigs[w].clear()
                    ep_timeout_penalized[w] = False

                ep_prev_round[w] = rnd
                ep_prev_lp[w] = lp

                enc = encode_frame(frame, cat, prep_steps=ep_prep_steps[w])
                if frame["phase"] == "PREP" and ep_prep_steps[w] >= cfg.max_prep_steps_per_round:
                    forced_readies += 1
                    if not ep_timeout_penalized[w]:
                        ep_timeout_penalized[w] = True
                        if ep_buf[w] and cfg.prep_timeout_penalty != 0.0:
                            ep_buf[w][-1].reward += cfg.prep_timeout_penalty
                    action_key = pick_force_unblock_action(enc)
                    step_cmds[w] = {
                        "op": "step",
                        "decision_id": frame["decision_id"],
                        "action_key": action_key,
                        "policy_version": 0,
                    }
                else:
                    if frame["phase"] == "PREP":
                        sig = prep_state_signature(frame)
                        visits = ep_seen_sigs[w].get(sig, 0)
                        ep_seen_sigs[w][sig] = visits + 1
                        if ep_buf[w] and visits >= 1:
                            repeat_states += 1
                            if cfg.repeat_state_penalty != 0.0:
                                ep_buf[w][-1].reward += cfg.repeat_state_penalty
                    if ep_ban_bands[w] or ep_ban_bonds[w] or (mode_ban_band_idxs and frame["phase"] == "BAND_DRAFT"):
                        spec = enc.action_tree.to_mask_spec()
                        masked = mask_opening_diversity(
                            frame,
                            spec,
                            ban_band_idxs=ep_ban_bands[w],
                            ban_bond_ids=ep_ban_bonds[w],
                            mode_ban_band_idxs=mode_ban_band_idxs,
                        )
                        if masked is not spec:
                            new_tm = torch.tensor(list(masked.type_mask_bytes), dtype=torch.bool)
                            new_tree = replace(
                                enc.action_tree,
                                type_mask=new_tm,
                                src_keys=masked.src_keys,
                                _type_mask_bytes=masked.type_mask_bytes,
                            )
                            enc = replace(enc, action_tree=new_tree)
                    batch_workers.append(w)
                    batch_frames.append(frame)
                    batch_encs.append(enc)

            if batch_encs:
                acts = model.act_batch(
                    batch_encs,
                    deterministic=False,
                    temperature=sampling_temperature,
                    device=device,
                    amp_bf16=cfg.amp_bf16,
                )
                for w, frame, enc, act in zip(batch_workers, batch_frames, batch_encs, acts):
                    a_type, a_src, a_tgt, a_opt = act["action_tuple"]
                    is_prep = frame["phase"] == "PREP"
                    if is_prep:
                        ep_prep_steps[w] += 1
                    ep_buf[w].append(
                        _Transition(
                            cat_ids=enc.cat_ids,
                            cont_feats=enc.cont_feats,
                            valid_mask=enc.valid_mask,
                            a_type=a_type,
                            a_src=a_src,
                            a_tgt=a_tgt,
                            a_opt=a_opt,
                            masks=act["masks"],
                            old_log_prob=act["log_prob"],
                            value=act["value"],
                            reward=cfg.step_penalty if is_prep else 0.0,
                            is_strategic=(not is_prep) or (a_type in STRATEGIC_ACTION_TYPES),
                            boss_id=active_boss_id(frame),
                        )
                    )
                    step_cmds[w] = {
                        "op": "step",
                        "decision_id": frame["decision_id"],
                        "action_key": act["action_key"],
                        "policy_version": 0,
                    }

            replies = sync_pool.exchange(step_cmds)
            reset_cmds: dict[int, dict[str, Any]] = {}
            next_active: dict[int, dict[str, Any]] = {}

            for w, rep in replies.items():
                if rep.get("terminal"):
                    win = bool(rep.get("victory"))
                    rnds = int(rep.get("roundsPassed", 0))
                    last_rnd = int(rep.get("lastRound", 14))
                    hid_cleared = bool(win and rnds > last_rnd)
                    if win:
                        wins += 1
                    if hid_cleared:
                        hidden_clears += 1
                    rounds_passed.append(rnds)
                    if ep_buf[w]:
                        ep_buf[w][-1].reward += cfg.victory_reward if win else cfg.defeat_reward
                        boss_dmg_ratio = float(rep.get("bossDmgRatio") or 0.0)
                        if (not win) and cfg.boss_dmg_defeat_bonus != 0.0 and boss_dmg_ratio > 0.0:
                            ep_buf[w][-1].reward += cfg.boss_dmg_defeat_bonus * boss_dmg_ratio
                        if hid_cleared and cfg.hidden_clear_bonus != 0.0:
                            ep_buf[w][-1].reward += cfg.hidden_clear_bonus
                        ep_buf[w][-1].done = True
                        all_episodes.append(ep_buf[w])
                    ep_buf[w] = []
                    ep_prev_round[w] = -1
                    ep_prev_lp[w] = -1
                    ep_initial_lp[w] = 0
                    ep_prep_steps[w] = 0
                    ep_seen_sigs[w].clear()
                    ep_timeout_penalized[w] = False
                    if next_ep < num_episodes:
                        reset_cmds[w] = _spawn_cmd(next_ep)
                        ep_ban_bands[w], ep_ban_bonds[w] = _sample_ep_bans(next_ep)
                        next_ep += 1
                else:
                    next_active[w] = rep

            if reset_cmds:
                next_active.update(sync_pool.exchange(reset_cmds))
            active_frames = next_active

    ep_dicts_sync: list[list[dict[str, Any]]] = [
        [
            {
                "cat_ids": t.cat_ids,
                "cont_feats": t.cont_feats,
                "valid_mask": t.valid_mask,
                "a_type": t.a_type,
                "a_src": t.a_src,
                "a_tgt": t.a_tgt,
                "a_opt": t.a_opt,
                "type_mask": t.masks.type_mask,
                "src_mask": t.masks.src_mask,
                "has_src": t.masks.has_src,
                "band_mask": t.masks.band_mask,
                "has_band": t.masks.has_band,
                "tgt_mask": t.masks.tgt_mask,
                "has_tgt": t.masks.has_tgt,
                "opt_mask": t.masks.opt_mask,
                "has_opt": t.masks.has_opt,
                "old_log_prob": t.old_log_prob,
                "value": t.value,
                "reward": t.reward,
                "done": t.done,
                "round_end": t.round_end,
                "is_strategic": t.is_strategic,
                "boss_id": t.boss_id,
            }
            for t in ep
        ]
        for ep in all_episodes
    ]
    batch, n_trans = _finalize_ppo_batch(
        ep_dicts_sync, cfg=cfg, ref_model=ref_model, device=device, teacher_model=teacher_model
    )
    stats = {
        "episodes": len(all_episodes),
        "transitions": n_trans,
        "win_rate": wins / max(1, len(all_episodes)),
        "hidden_clears": hidden_clears,
        "avg_rounds_passed": sum(rounds_passed) / max(1, len(rounds_passed)),
        "forced_readies": forced_readies,
        "repeat_states": repeat_states,
        "sim_errors": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return batch, stats


def band_diversity_loss(log_probs: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Penalize batch-level band collapse without requiring each state to be random.

    Each opening contributes one probability vector. The target is the mean of
    per-opening legal-uniform distributions, so unavailable bands get no target
    mass. Compute KL(target || mean policy) in log space: unlike Shannon entropy,
    this retains a useful gradient when a legal band's probability is almost zero.
    """
    if log_probs.ndim != 2 or log_probs.shape != legal_mask.shape or log_probs.shape[0] == 0:
        raise ValueError("Expected a nonempty [openings, bands] distribution and matching mask")
    if not bool(legal_mask.any(dim=1).all()):
        raise ValueError("Every opening must have at least one legal band")
    available = legal_mask.any(dim=0)
    target = (legal_mask.float() / legal_mask.sum(dim=1, keepdim=True))[..., available].mean(dim=0)
    # Drop globally unavailable columns before logsumexp to avoid all -inf gradients.
    legal_lp = log_probs[:, available].masked_fill(~legal_mask[:, available], -torch.inf)
    marginal_lp = torch.logsumexp(legal_lp, dim=0) - math.log(log_probs.shape[0])
    loss = (target * (target.log() - marginal_lp)).sum()
    return loss, marginal_lp


def ppo_update(
    model: StrongholdPolicyNet,
    optimizer: torch.optim.Optimizer,
    rollout: dict[str, torch.Tensor],
    *,
    cfg: PPOConfig | None = None,
    critic_only: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Run clipped Masked PPO epochs with optional critic-only warm-up and target-KL early stopping."""
    c = cfg if cfg is not None else PPOConfig()
    if str(device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    model.train()
    n = int(rollout["a_type"].shape[0])
    if not math.isfinite(c.band_diversity_coef) or c.band_diversity_coef < 0:
        raise ValueError("band_diversity_coef must be finite and nonnegative")
    explained_var = 0.0
    if "values" in rollout and n > 1:
        y_true = rollout["returns"].detach().float()
        y_pred = rollout["values"].detach().float()
        var_y = float(torch.var(y_true, unbiased=False).item())
        if var_y > 1e-8:
            var_err = float(torch.var(y_true - y_pred, unbiased=False).item())
            explained_var = 1.0 - var_err / var_y
    band_rows = (rollout["a_type"] == TYPE_BAND) & rollout["has_band"]
    opening_batch = None
    if c.band_diversity_coef > 0 and not critic_only and bool(band_rows.any()):
        opening_batch = {
            k: rollout[k][band_rows].to(device)
            for k in ("cat_ids", "cont_feats", "valid_mask", "band_mask")
        }

    saved_req_grad: list[tuple[nn.Parameter, bool]] = []
    if critic_only:
        critic_ids = {id(p) for p in _critic_parameters(model)}
        for p in model.parameters():
            saved_req_grad.append((p, p.requires_grad))
            p.requires_grad_(id(p) in critic_ids)

    value_bins = getattr(model, "value_bins", None)
    sum_ploss = 0.0
    sum_vloss = 0.0
    sum_aux_loss = 0.0
    n_aux_batches = 0
    sum_ent = 0.0
    sum_explore_ent = 0.0
    sum_strat_ent = 0.0
    n_strat_batches = 0
    sum_open_ent = 0.0
    sum_band_diversity = 0.0
    sum_band_marginal_ent = 0.0
    sum_band_max_prob = 0.0
    n_open_batches = 0
    sum_kl_bc = 0.0
    sum_distill_teacher = 0.0
    sum_distill_self = 0.0
    n_distill_teacher_batches = 0
    n_distill_self_batches = 0
    use_distill = (
        c.distill_coef > 0.0 and not critic_only and "ref_dist_type" in rollout and "is_teacher" in rollout
    )
    distill_self_coef = c.distill_self_coef if c.distill_self_coef >= 0.0 else c.distill_coef
    sum_approx_kl = 0.0
    sum_clip = 0.0
    n_batches = 0
    epochs_ran = 0
    early_stopped = 0.0

    try:
        for _ in range(c.ppo_epochs):
            perm = torch.randperm(n)
            ep_kl_sum = 0.0
            ep_batches = 0
            epochs_ran += 1

            for start in range(0, n, c.minibatch_size):
                idx = perm[start : start + c.minibatch_size]
                mb = {k: v[idx].to(device, non_blocking=True) for k, v in rollout.items()}

                with amp_autocast(device, c.amp_bf16):
                    out = model.evaluate_batch(mb, return_dists=use_distill)
                new_lp = out["log_prob"]
                old_lp = mb["old_log_prob"]
                adv = mb["advantages"]

                if "value_logits" in out and value_bins is not None:
                    value_loss = two_hot_loss(out["value_logits"], mb["returns"], value_bins)
                else:
                    value_loss = nn.functional.mse_loss(out["value"], mb["returns"])
                aux_loss = torch.zeros((), device=device)
                if c.aux_coef > 0.0 and not critic_only and "aux_raw" in out and "aux_victory" in mb:
                    aux_loss, _ = auxiliary_loss(out["aux_raw"], mb)
                    sum_aux_loss += float(aux_loss.item())
                    n_aux_batches += 1
                ent_vec = out["entropy"]
                entropy = ent_vec.mean()
                substep_ent = (
                    out["type_ent"]
                    + out["band_ent"]
                    + float(c.src_ent_weight) * out["src_ent"]
                    + float(c.tgt_ent_weight) * out["tgt_ent"]
                    + float(c.opt_ent_weight) * out["opt_ent"]
                )
                is_strat = mb.get("is_strategic")
                strat_ent_bonus = torch.zeros((), device=device)
                open_mask = (mb["a_type"] == TYPE_BAND) | (mb["a_type"] == TYPE_BOND_GROUP)
                if open_mask.any():
                    sum_open_ent += float(ent_vec[open_mask].mean().item())
                    n_open_batches += 1
                if is_strat is not None:
                    if is_strat.any():
                        strat_ent_mean = ent_vec[is_strat].mean()
                        sum_strat_ent += float(strat_ent_mean.item())
                        n_strat_batches += 1
                        if c.strategic_ent_coef > 0.0:
                            strat_ent_bonus = strat_ent_mean
                    # Keep full entropy on macro-strategic decisions (band/bond/SP/choice) scaled by
                    # strategic_ent_mult, while down-weighting PREP src/tgt/opt to prevent 36x4 MOVE hacking.
                    explore_ent_vec = torch.where(
                        is_strat,
                        ent_vec * float(c.strategic_ent_mult),
                        substep_ent,
                    )
                else:
                    explore_ent_vec = substep_ent
                weighted_entropy = explore_ent_vec.mean()
                diversity_loss = torch.zeros((), device=device)
                if opening_batch is not None:
                    # Use all openings, not the few that happen to land in this
                    # transition minibatch. This avoids PREP dilution and noisy
                    # minibatch balance targets. It shares the PPO optimizer step.
                    with amp_autocast(device, c.amp_bf16):
                        opening_lp = model.band_log_probs(opening_batch)
                    diversity_loss, marginal_lp = band_diversity_loss(
                        opening_lp, opening_batch["band_mask"]
                    )
                    with torch.no_grad():
                        sum_band_marginal_ent += float(-(marginal_lp.exp() * marginal_lp).sum())
                        sum_band_max_prob += float(marginal_lp.exp().max())

                if critic_only:
                    policy_loss = torch.zeros((), device=device)
                    kl_bc = torch.zeros((), device=device)
                    approx_kl = torch.zeros((), device=device)
                    clip_frac = torch.zeros((), device=device)
                    loss = value_loss
                else:
                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - c.clip_eps, 1.0 + c.clip_eps) * adv
                    p_weights = mb.get("policy_weight")
                    if p_weights is not None:
                        pw = p_weights.float()
                        policy_loss = -(torch.min(surr1, surr2) * pw).sum() / pw.sum().clamp_min(1e-6)
                    else:
                        policy_loss = -torch.min(surr1, surr2).mean()
                    if c.kl_coef > 0 and "ref_log_prob" in mb:
                        diff = new_lp - mb["ref_log_prob"]
                        if c.ref_huber_delta > 0.0:
                            kl_bc = nn.functional.huber_loss(
                                diff, torch.zeros_like(diff), delta=float(c.ref_huber_delta)
                            )
                        else:
                            kl_bc = 0.5 * (diff ** 2).mean()
                    else:
                        kl_bc = torch.zeros((), device=device)
                    approx_kl = 0.5 * (log_ratio ** 2).mean()
                    clip_frac = ((ratio - 1.0).abs() > c.clip_eps).float().mean()
                    distill_loss = torch.zeros((), device=device)
                    if use_distill:
                        # Group-normalized so the scarce teacher rows are not diluted by the self rows.
                        kl_rows = distillation_kl(out, mb)
                        teacher_rows = mb["is_teacher"]
                        if bool(teacher_rows.any()):
                            kl_teacher = kl_rows[teacher_rows].mean()
                            distill_loss = distill_loss + c.distill_coef * kl_teacher
                            sum_distill_teacher += float(kl_teacher.item())
                            n_distill_teacher_batches += 1
                        if bool((~teacher_rows).any()):
                            kl_self = kl_rows[~teacher_rows].mean()
                            distill_loss = distill_loss + distill_self_coef * kl_self
                            sum_distill_self += float(kl_self.item())
                            n_distill_self_batches += 1
                    loss = (
                        policy_loss
                        + c.vf_coef * value_loss
                        + c.aux_coef * aux_loss
                        - c.ent_coef * weighted_entropy
                        - c.strategic_ent_coef * strat_ent_bonus
                        + c.kl_coef * kl_bc
                        + c.band_diversity_coef * diversity_loss
                        + distill_loss
                    )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                params_to_clip = [p for p in model.parameters() if p.requires_grad]
                nn.utils.clip_grad_norm_(params_to_clip, c.grad_clip)
                optimizer.step()

                sum_ploss += float(policy_loss.item())
                sum_band_diversity += float(diversity_loss.detach())
                sum_vloss += float(value_loss.item())
                sum_ent += float(entropy.item())
                sum_explore_ent += float(weighted_entropy.item())
                sum_kl_bc += float(kl_bc.item())
                kl_val = float(approx_kl.item())
                sum_approx_kl += kl_val
                sum_clip += float(clip_frac.item())
                ep_kl_sum += kl_val
                ep_batches += 1
                n_batches += 1

            if (not critic_only) and c.target_kl > 0.0 and (ep_kl_sum / max(1, ep_batches)) > c.target_kl:
                early_stopped = 1.0
                break
    finally:
        if saved_req_grad:
            for p, req in saved_req_grad:
                p.requires_grad_(req)

    denom = max(1, n_batches)
    return {
        "policy_loss": sum_ploss / denom,
        "value_loss": sum_vloss / denom,
        "aux_loss": sum_aux_loss / max(1, n_aux_batches),
        "explained_var": explained_var,
        "entropy": sum_ent / denom,
        "explore_entropy": sum_explore_ent / denom,
        "strategic_entropy": sum_strat_ent / max(1, n_strat_batches),
        "opening_entropy": sum_open_ent / max(1, n_open_batches),
        "band_diversity_loss": sum_band_diversity / denom,
        "band_marginal_entropy": sum_band_marginal_ent / denom,
        "band_max_prob": sum_band_max_prob / denom,
        "kl_to_bc": sum_kl_bc / denom,
        "distill_kl_teacher": sum_distill_teacher / max(1, n_distill_teacher_batches),
        "distill_kl_self": sum_distill_self / max(1, n_distill_self_batches),
        "approx_kl": sum_approx_kl / denom,
        "clip_frac": sum_clip / denom,
        "epochs_ran": float(epochs_ran),
        "early_stopped": early_stopped,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Masked PPO fine-tuning & curriculum transfer for solo Stronghold Protocol.")
    parser.add_argument("--modes", type=str, default="tier1", help="Target solo modes preset (tier1, tier2, 5-8) or comma list")
    parser.add_argument("--eval-modes", type=str, default="", help="Optional eval modes (defaults to --modes)")
    parser.add_argument("--mix-modes", type=str, default="", help="Optional easier curriculum anchor modes (e.g. tier1)")
    parser.add_argument("--mix-ratio-start", type=float, default=0.0, help="Initial fraction of episodes from --mix-modes")
    parser.add_argument("--mix-ratio-end", type=float, default=0.0, help="Final fraction of episodes from --mix-modes")
    parser.add_argument("--mix-anneal-updates", type=int, default=0, help="Post-warmup updates over which mix_ratio anneals (0=all)")
    parser.add_argument("--init-ckpt", type=str, default="", help="Optional BC/PPO checkpoint path")
    parser.add_argument("--ref-ckpt", type=str, default="", help="Optional frozen reference ckpt for KL anchor (defaults to --init-ckpt)")
    parser.add_argument("--updates", type=int, default=60, help="Total PPO rollout+update iterations")
    parser.add_argument("--episodes-per-update", type=int, default=32)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--min-batch", type=int, default=0, help="Async dynamic batch target size (0 = auto)")
    parser.add_argument("--batch-timeout-ms", type=float, default=2.0, help="Async dynamic batch wait window (ms)")
    parser.add_argument("--sync-rollout", action="store_true", help="Disable AsyncActorPool and use legacy RoomPool")
    parser.add_argument("--lr", type=float, default=3e-5, help="Initial actor + backbone LR")
    parser.add_argument("--lr-end", type=float, default=-1.0, help="Optional final LR for cosine decay (<0 disables)")
    parser.add_argument("--critic-lr", type=float, default=2e-4, help="Critic warm-up LR (also upper cap for joint critic LR)")
    parser.add_argument("--critic-lr-mult", type=float, default=1.0, help="Critic (value_head) LR multiplier relative to --lr during joint PPO")
    parser.add_argument("--critic-lr-min", type=float, default=0.0, help="Minimum Critic (value_head) LR floor during joint PPO cosine decay")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value function loss coefficient")
    parser.add_argument("--critic-warmup", type=int, default=3, help="Initial updates training value_head only")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Initial entropy bonus coefficient")
    parser.add_argument("--ent-coef-end", type=float, default=-1.0, help="Optional final entropy coef for linear annealing (<0 disables)")
    parser.add_argument("--strategic-ent-mult", type=float, default=1.0, help="Entropy multiplier on macro-strategic decisions")
    parser.add_argument("--strategic-ent-coef", type=float, default=0.0, help="Decoupled entropy bonus coef over strategic transitions only")
    parser.add_argument("--band-diversity-coef", type=float, default=0.0, help="Batch opening-band KL penalty coefficient (0 disables)")
    parser.add_argument("--band-diversity-coef-end", type=float, default=-1.0, help="Final band diversity coefficient for linear annealing (-1 keeps constant)")
    parser.add_argument("--strategic-ent-coef-end", type=float, default=-1.0, help="Optional final strategic_ent_coef for linear annealing (<0 disables)")
    parser.add_argument("--ban-bands", type=str, default="", help="Comma-separated opening bandIds to mask probabilistically during training (e.g. 'band_cannot')")
    parser.add_argument("--ban-band-prob", type=float, default=0.0, help="Per-episode probability of masking --ban-bands during training rollouts")
    parser.add_argument("--tier1-ban-bands", type=str, default="band_weakness", help="Always ban these bandIds in L1-4 training episodes, including replay mix; empty string disables; evaluation stays unrestricted")
    parser.add_argument("--ban-bond-groups", type=str, default="", help="Comma-separated core bondIds whose INFO_CHECK group is masked probabilistically (e.g. 'lethaniaShip')")
    parser.add_argument("--ban-bond-group-prob", type=float, default=0.0, help="Per-episode probability of masking --ban-bond-groups during training rollouts")
    parser.add_argument("--src-ent-weight", type=float, default=0.5, help="Non-strategic step-2 source-pointer entropy weight")
    parser.add_argument("--tgt-ent-weight", type=float, default=0.15, help="Non-strategic step-3 target-tile pointer entropy weight")
    parser.add_argument("--opt-ent-weight", type=float, default=0.15, help="Non-strategic step-4 facing/replace-slot entropy weight")
    parser.add_argument("--kl-coef", type=float, default=0.05, help="Initial KL anchor penalty to reference checkpoint")
    parser.add_argument("--kl-coef-end", type=float, default=-1.0, help="Optional final KL coef for linear annealing (<0 disables)")
    parser.add_argument("--kl-anneal-updates", type=int, default=0, help="Post-warmup updates over which kl_coef anneals (0=all)")
    parser.add_argument("--teacher-ckpt", type=str, default="", help="Specialist teacher checkpoint distilled on episodes whose active boss is --teacher-boss")
    parser.add_argument("--teacher-boss", type=str, default="boss_17", help="Boss id routed to --teacher-ckpt; all other rows self-distill from the frozen init/--ref-ckpt policy")
    parser.add_argument("--distill-coef", type=float, default=0.0, help="Weight of the per-head KL(reference || student) distillation loss (0 disables; recipe unchanged)")
    parser.add_argument("--distill-self-coef", type=float, default=-1.0, help="Weight for the self-distillation group (<0 reuses --distill-coef)")
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=0.995, help="Step-wise discount factor (used when --round-discount is off)")
    parser.add_argument("--round-discount", action="store_true", help="Use intra-round gamma_intra=1.0 and cross-round gamma_round")
    parser.add_argument("--gamma-intra", type=float, default=-1.0, help="Override intra-round gamma (>=0 enables round-boundary discounting)")
    parser.add_argument("--gamma-round", type=float, default=0.97, help="Cross-round discount factor at combat boundaries")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda (applied at round boundaries when round discounting is active)")
    parser.add_argument("--gae-lambda-intra", type=float, default=-1.0, help="Override intra-round GAE lambda (<0 defaults to 1.0 with --round-discount)")
    parser.add_argument("--opening-mc-adv", action="store_true", help="Use exact round-discounted MC return/advantage on Round-0 opening actions with separate normalization")
    parser.add_argument("--step-penalty", type=float, default=-0.0005, help="Per-PREP-step penalty")
    parser.add_argument("--prep-timeout-penalty", type=float, default=0.0, help="Extra penalty once per round on PREP step cap timeout")
    parser.add_argument("--repeat-state-penalty", type=float, default=0.0, help="Extra penalty when a PREP action returns to a visited state")
    parser.add_argument("--round-survive-bonus", type=float, default=0.06)
    parser.add_argument("--lp-loss-penalty", type=float, default=-0.025)
    parser.add_argument("--lp-loss-mode", type=str, default="absolute", choices=LP_LOSS_MODES, help="LP-loss penalty unit: absolute (raw HP) or fraction (HP lost / initial band HP)")
    parser.add_argument("--victory-reward", type=float, default=1.0)
    parser.add_argument("--defeat-reward", type=float, default=-1.0)
    parser.add_argument("--hidden-clear-bonus", type=float, default=0.0, help="Extra terminal reward for clearing round-15 Hidden Core")
    parser.add_argument("--boss-dmg-defeat-bonus", type=float, default=0.0, help="Shaped defeat credit: +bonus * R14 boss HP damage ratio")
    parser.add_argument("--boss-weights", type=str, default="", help="Prioritized target-mode boss multipliers, e.g. 'boss_17:0' or 'boss_4:2,boss_12:2'")
    parser.add_argument("--eval-boss-weights", type=str, default="", help="Optional eval-mode boss multipliers (e.g. 'boss_17:0' to exclude boss_17 from eval)")
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:<idx>")
    parser.add_argument("--amp-bf16", action="store_true", help="Enable CUDA bfloat16 autocast for rollouts, ref eval, and PPO updates (keeps logits/losses in fp32)")
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=5, help="Run held-out evaluation every N updates (0=end only)")
    parser.add_argument("--eval-seed-start", type=int, default=9000)
    parser.add_argument("--eval-temp", type=float, default=0.0)
    parser.add_argument("--no-break-cycles", action="store_true")
    parser.add_argument("--save-every", type=int, default=10, help="Save latest checkpoint every N updates")
    parser.add_argument("--out", type=str, default="checkpoints/ppo_solo_t1_last.pt")
    parser.add_argument("--best-out", type=str, default="", help="Optional path to save highest-win-rate eval checkpoint")
    args = parser.parse_args(argv)
    if not math.isfinite(args.band_diversity_coef) or args.band_diversity_coef < 0:
        parser.error("--band-diversity-coef must be finite and nonnegative")
    if not math.isfinite(args.band_diversity_coef_end) or (args.band_diversity_coef_end < 0 and args.band_diversity_coef_end != -1):
        parser.error("--band-diversity-coef-end must be -1 or finite and nonnegative")
    if not math.isfinite(args.vf_coef) or args.vf_coef < 0.0:
        parser.error("--vf-coef must be finite and nonnegative")
    if not math.isfinite(args.critic_lr_mult) or args.critic_lr_mult <= 0.0:
        parser.error("--critic-lr-mult must be finite and positive")
    if not math.isfinite(args.critic_lr_min) or args.critic_lr_min < 0.0:
        parser.error("--critic-lr-min must be finite and nonnegative")
    if not math.isfinite(args.distill_coef) or args.distill_coef < 0.0:
        parser.error("--distill-coef must be finite and nonnegative")
    if not math.isfinite(args.distill_self_coef):
        parser.error("--distill-self-coef must be finite")
    if args.distill_coef > 0.0:
        if not args.teacher_ckpt:
            parser.error("--distill-coef > 0 requires --teacher-ckpt")
        if not args.teacher_boss:
            parser.error("--distill-coef > 0 requires --teacher-boss")
        if not args.init_ckpt:
            parser.error("--distill-coef > 0 requires --init-ckpt (the self-distillation reference)")

    modes = parse_solo_modes(args.modes)
    eval_modes = parse_solo_modes(args.eval_modes) if args.eval_modes else modes
    mix_modes = parse_solo_modes(args.mix_modes) if args.mix_modes else ()
    boss_weights = parse_boss_weights(args.boss_weights)
    eval_boss_weights = parse_boss_weights(args.eval_boss_weights)
    ban_bands = parse_id_list(args.ban_bands)
    tier1_ban_bands = parse_id_list(args.tier1_ban_bands)
    ban_bond_groups = parse_id_list(args.ban_bond_groups)
    device = resolve_device(args.device)
    amp_active = resolve_amp_dtype(device, args.amp_bf16) is not None
    print(
        f"Using device: {describe_device(device)} | modes={modes}"
        + (f" | mix={mix_modes} ({args.mix_ratio_start:.2f}->{args.mix_ratio_end:.2f})" if mix_modes else "")
        + (
            f" | distill={args.distill_coef:g}(self={args.distill_self_coef if args.distill_self_coef >= 0.0 else args.distill_coef:g})"
            f" teacher={args.teacher_ckpt}@{args.teacher_boss}"
            if args.distill_coef > 0.0
            else ""
        )
        + (f" | boss_weights={boss_weights}" if boss_weights else "")
        + (f" | eval_boss_weights={eval_boss_weights}" if eval_boss_weights else "")
        + (f" | ban_bands={ban_bands}@{args.ban_band_prob:.2f}" if (ban_bands and args.ban_band_prob > 0.0) else "")
        + (f" | tier1_ban_bands={tier1_ban_bands} (train only)" if tier1_ban_bands else "")
        + (f" | ban_bonds={ban_bond_groups}@{args.ban_bond_group_prob:.2f}" if (ban_bond_groups and args.ban_bond_group_prob > 0.0) else "")
        + (f" | lp_loss={args.lp_loss_penalty}({args.lp_loss_mode})" if args.lp_loss_mode != "absolute" else "")
        + (" | opening_mc_adv=on" if args.opening_mc_adv else "")
        + (
            " | amp=bf16"
            if amp_active
            else (f" | amp=fp32 (bf16 unavailable on {device})" if args.amp_bf16 else "")
        )
        + (
            f" | critic_lr_mult={args.critic_lr_mult:g} critic_lr_min={args.critic_lr_min:.1e}"
            if (args.critic_lr_mult != 1.0 or args.critic_lr_min > 0.0)
            else ""
        ),
        flush=True,
    )

    cat = get_catalog()
    if args.init_ckpt:
        # Force dropout=0.0 in PPO so train() and eval() produce strictly identical policy ratios
        model, _ = load_checkpoint(args.init_ckpt, catalog=cat, device=device, dropout_override=0.0)
        ref_path = args.ref_ckpt or args.init_ckpt
        use_ref = (args.kl_coef > 0.0) or (args.kl_coef_end > 0.0) or (args.distill_coef > 0.0)
        if use_ref:
            ref_model, _ = load_checkpoint(ref_path, catalog=cat, device=device, dropout_override=0.0)
            for p in ref_model.parameters():
                p.requires_grad_(False)
        else:
            ref_model = None
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Loaded init checkpoint {args.init_ckpt} ({n_params:,} params, cfg={model.cfg})", flush=True)
    else:
        model = StrongholdPolicyNet(catalog=cat, config=PolicyConfig()).to(device)
        ref_model = None

    teacher_model: StrongholdPolicyNet | None = None
    if args.distill_coef > 0.0:
        teacher_model, _ = load_checkpoint(args.teacher_ckpt, catalog=cat, device=device, dropout_override=0.0)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(
            f"Loaded teacher checkpoint {args.teacher_ckpt} for {args.teacher_boss} "
            f"({sum(p.numel() for p in teacher_model.parameters()):,} params, cfg={teacher_model.cfg}); "
            f"self-distillation reference: {args.ref_ckpt or args.init_ckpt}",
            flush=True,
        )

    gamma_intra: float | None = None
    if args.gamma_intra >= 0.0:
        gamma_intra = float(args.gamma_intra)
    elif args.round_discount:
        gamma_intra = 1.0

    gae_lambda_intra: float | None = None
    if args.gae_lambda_intra >= 0.0:
        gae_lambda_intra = float(args.gae_lambda_intra)
    elif gamma_intra is not None:
        gae_lambda_intra = 1.0

    warmup = args.critic_warmup if args.init_ckpt else 0
    ppo_cfg = PPOConfig(
        gamma=args.gamma,
        gamma_intra=gamma_intra,
        gamma_round=args.gamma_round,
        gae_lambda=args.gae_lambda,
        gae_lambda_intra=gae_lambda_intra,
        opening_mc_adv=args.opening_mc_adv,
        vf_coef=args.vf_coef,
        lr=args.lr,
        critic_lr=args.critic_lr,
        critic_lr_mult=args.critic_lr_mult,
        critic_lr_min=args.critic_lr_min,
        critic_warmup_updates=warmup,
        ppo_epochs=args.ppo_epochs,
        ent_coef=args.ent_coef,
        strategic_ent_mult=args.strategic_ent_mult,
        strategic_ent_coef=args.strategic_ent_coef,
        band_diversity_coef=args.band_diversity_coef,
        src_ent_weight=args.src_ent_weight,
        tgt_ent_weight=args.tgt_ent_weight,
        opt_ent_weight=args.opt_ent_weight,
        kl_coef=args.kl_coef if ref_model is not None else 0.0,
        target_kl=args.target_kl,
        minibatch_size=args.minibatch_size,
        amp_bf16=args.amp_bf16,
        step_penalty=args.step_penalty,
        prep_timeout_penalty=args.prep_timeout_penalty,
        repeat_state_penalty=args.repeat_state_penalty,
        round_survive_bonus=args.round_survive_bonus,
        lp_loss_penalty=args.lp_loss_penalty,
        lp_loss_mode=args.lp_loss_mode,
        victory_reward=args.victory_reward,
        defeat_reward=args.defeat_reward,
        hidden_clear_bonus=args.hidden_clear_bonus,
        boss_dmg_defeat_bonus=args.boss_dmg_defeat_bonus,
        ban_bands=ban_bands,
        ban_band_prob=args.ban_band_prob,
        tier1_ban_bands=tier1_ban_bands,
        ban_bond_groups=ban_bond_groups,
        ban_bond_group_prob=args.ban_bond_group_prob,
        distill_coef=args.distill_coef,
        distill_self_coef=args.distill_self_coef,
        distill_teacher_boss=args.teacher_boss if args.distill_coef > 0.0 else "",
    )
    init_critic_ppo_lr = compute_critic_ppo_lr(
        ppo_cfg.lr,
        critic_lr_mult=ppo_cfg.critic_lr_mult,
        critic_lr_min=ppo_cfg.critic_lr_min,
        critic_lr_cap=ppo_cfg.critic_lr,
    )
    critic_opt = torch.optim.AdamW(model.value_head.parameters(), lr=ppo_cfg.critic_lr, weight_decay=1e-4)
    full_opt = build_ppo_optimizer(model, lr=ppo_cfg.lr, critic_lr=init_critic_ppo_lr, weight_decay=1e-4)

    eval_seeds = [args.eval_seed_start + i for i in range(args.eval_episodes)]
    eval_episode_modes = [eval_modes[i % len(eval_modes)] for i in range(args.eval_episodes)]
    eval_boss_ids = (
        build_curriculum_episode_bosses(
            eval_episode_modes,
            eval_modes,
            eval_boss_weights,
            cat,
            rng_seed=args.eval_seed_start,
        )
        if eval_boss_weights
        else None
    )
    best_score = (-1.0, -1.0, -1.0)  # (win_rate, hidden_clear_rate, avg_rounds_passed)
    best_out = args.best_out or str(Path(args.out).with_name(Path(args.out).stem + "_best.pt"))

    actor_pool: AsyncActorPool | None = (
        AsyncActorPool(
            num_workers=args.workers,
            min_batch=args.min_batch,
            batch_timeout_ms=args.batch_timeout_ms,
        )
        if not args.sync_rollout
        else None
    )

    def _run_eval(label: str, upd: int) -> None:
        nonlocal best_score
        if args.eval_episodes <= 0:
            return
        ev = evaluate_policy_solo(
            model,
            modes=eval_modes,
            seeds=eval_seeds,
            episode_boss_ids=eval_boss_ids,
            num_workers=args.workers,
            deterministic=(args.eval_temp <= 0.0),
            temperature=args.eval_temp,
            break_cycles=not args.no_break_cycles,
            device=device,
            catalog=cat,
            pool=actor_pool,
            use_async_pool=not args.sync_rollout,
            min_batch=args.min_batch,
            batch_timeout_ms=args.batch_timeout_ms,
            amp_bf16=args.amp_bf16,
        )
        print(f"[{label}] live eval: {json.dumps(ev, ensure_ascii=False)}", flush=True)
        score = (float(ev["win_rate"]), float(ev.get("hidden_clear_rate", 0.0)), float(ev["avg_rounds_passed"]))
        if score > best_score:
            best_score = score
            save_checkpoint(model, best_out, extra={"update": upd, "eval": ev, "modes": list(eval_modes), "device": device})
            print(
                f"[{label}] new best checkpoint -> {best_out} "
                f"(win={score[0]*100:.1f}%, hid={score[1]*100:.1f}%, rounds={score[2]:.2f})",
                flush=True,
            )

    total_rl_updates = max(1, args.updates - warmup)
    mix_anneal_span = args.mix_anneal_updates if args.mix_anneal_updates > 0 else total_rl_updates
    mix_cursor = 0
    tgt_cursor = 0

    try:
        # Baseline eval before PPO updates
        _run_eval("INIT", 0)

        for upd in range(1, args.updates + 1):
            is_warmup = upd <= warmup
            if is_warmup:
                cur_mix = args.mix_ratio_start
                cur_lr = args.lr
                cur_critic_lr = args.critic_lr
                cur_ent = args.ent_coef
                cur_strat_ent = args.strategic_ent_coef
                cur_band_diversity = args.band_diversity_coef
                cur_kl = args.kl_coef if ref_model is not None else 0.0
            else:
                rl_step = upd - warmup - 1
                prog = rl_step / max(1, total_rl_updates - 1) if total_rl_updates > 1 else 1.0
                mix_prog = min(1.0, rl_step / max(1, mix_anneal_span))
                cur_mix = _schedule_linear(args.mix_ratio_start, args.mix_ratio_end, mix_prog)
                cur_lr = _schedule_cosine(args.lr, args.lr_end, prog) if args.lr_end >= 0.0 else args.lr
                cur_critic_lr = compute_critic_ppo_lr(
                    cur_lr,
                    critic_lr_mult=ppo_cfg.critic_lr_mult,
                    critic_lr_min=ppo_cfg.critic_lr_min,
                    critic_lr_cap=ppo_cfg.critic_lr,
                )
                cur_ent = _schedule_linear(args.ent_coef, args.ent_coef_end, prog) if args.ent_coef_end >= 0.0 else args.ent_coef
                cur_strat_ent = (
                    _schedule_linear(args.strategic_ent_coef, args.strategic_ent_coef_end, prog)
                    if args.strategic_ent_coef_end >= 0.0
                    else args.strategic_ent_coef
                )
                cur_band_diversity = (
                    _schedule_linear(args.band_diversity_coef, args.band_diversity_coef_end, prog)
                    if args.band_diversity_coef_end >= 0 else args.band_diversity_coef
                )
                if ref_model is not None:
                    kl_prog = min(1.0, rl_step / max(1, args.kl_anneal_updates)) if args.kl_anneal_updates > 0 else prog
                    cur_kl = _schedule_linear(args.kl_coef, args.kl_coef_end, kl_prog) if args.kl_coef_end >= 0.0 else args.kl_coef
                else:
                    cur_kl = 0.0
                set_ppo_optimizer_lrs(full_opt, actor_lr=cur_lr, critic_lr=cur_critic_lr)
                ppo_cfg.ent_coef = cur_ent
                ppo_cfg.strategic_ent_coef = cur_strat_ent
                ppo_cfg.band_diversity_coef = cur_band_diversity
                ppo_cfg.kl_coef = cur_kl

            ep_modes = build_curriculum_episode_modes(
                args.episodes_per_update,
                modes,
                mix_modes=mix_modes,
                mix_ratio=cur_mix,
                mix_offset=mix_cursor,
                target_offset=tgt_cursor,
            )
            n_mix_cur = (
                min(args.episodes_per_update, max(0, int(round(args.episodes_per_update * min(1.0, cur_mix)))))
                if (mix_modes and cur_mix > 0.0)
                else 0
            )
            mix_cursor += n_mix_cur
            tgt_cursor += args.episodes_per_update - n_mix_cur

            ep_bosses = build_curriculum_episode_bosses(
                ep_modes,
                modes,
                boss_weights,
                cat,
                rng_seed=args.seed + upd * 1009,
            )

            rollout, r_stats = collect_ppo_rollouts(
                model,
                ref_model=ref_model,
                teacher_model=teacher_model,
                num_episodes=args.episodes_per_update,
                modes=modes,
                episode_modes=ep_modes,
                episode_bosses=ep_bosses,
                seed_start=args.seed + (upd - 1) * args.episodes_per_update,
                num_workers=args.workers,
                ppo_cfg=ppo_cfg,
                device=device,
                catalog=cat,
                pool=actor_pool,
                use_async_pool=not args.sync_rollout,
                min_batch=args.min_batch,
                batch_timeout_ms=args.batch_timeout_ms,
            )
            u_stats = ppo_update(
                model,
                critic_opt if is_warmup else full_opt,
                rollout,
                cfg=ppo_cfg,
                critic_only=is_warmup,
                device=device,
            )
            tag = f"WARMUP {upd:02d}/{warmup:02d}" if is_warmup else f"PPO {upd:02d}/{args.updates:02d}"
            stop_flag = " [KL-STOP]" if u_stats["early_stopped"] > 0 else ""
            bs_info = f" bs={r_stats['avg_batch_size']:.1f}" if "avg_batch_size" in r_stats else ""
            hid_info = f" hid={r_stats['hidden_clears']}" if r_stats.get("hidden_clears", 0) > 0 else ""
            rep_info = f" rep_st={r_stats['repeat_states']}" if r_stats.get("repeat_states", 0) > 0 else ""
            err_info = f" sim_err={r_stats['sim_errors']}" if r_stats.get("sim_errors", 0) > 0 else ""
            sched_info = ""
            if (
                mix_modes
                or args.ent_coef_end >= 0.0
                or args.kl_coef_end >= 0.0
                or args.lr_end >= 0.0
                or args.critic_lr_mult != 1.0
                or args.critic_lr_min > 0.0
            ):
                c_lr_str = f" c_lr={cur_critic_lr:.1e}" if abs(cur_critic_lr - cur_lr) > 1e-12 else ""
                sched_info = (
                    f" [lr={cur_lr:.1e}{c_lr_str} ent_c={cur_ent:.4f} kl_c={cur_kl:.4f}"
                    + (f" mix={cur_mix:.2f}]" if mix_modes else "]")
                )
            strat_info = (
                f" s_ent={u_stats['strategic_entropy']:.2f} o_ent={u_stats['opening_entropy']:.2f}"
                if u_stats.get("strategic_entropy", 0.0) > 0.0
                else ""
            )
            distill_info = ""
            if teacher_model is not None and not is_warmup:
                distill_info = (
                    f" distill[T rows={float(rollout['is_teacher'].float().mean())*100:.1f}% "
                    f"kl_T={u_stats['distill_kl_teacher']:.4f} kl_S={u_stats['distill_kl_self']:.4f}]"
                )
            print(
                f"[{tag}] "
                f"win={r_stats['win_rate']*100:.1f}%{hid_info} rounds={r_stats['avg_rounds_passed']:.2f} "
                f"steps={r_stats['transitions']} forced_rdy={r_stats['forced_readies']}{rep_info}{bs_info}{err_info} "
                f"({r_stats['elapsed_sec']:.1f}s) | "
                f"ploss={u_stats['policy_loss']:.4f} vloss={u_stats['value_loss']:.4f} ev={u_stats['explained_var']:.2f} "
                f"ent={u_stats['entropy']:.3f} e_ent={u_stats['explore_entropy']:.2f}{strat_info} akl={u_stats['approx_kl']:.4f} "
                f"kl_bc={u_stats['kl_to_bc']:.4f}{distill_info} clip={u_stats['clip_frac']*100:.1f}%{sched_info}{stop_flag}",
                flush=True,
            )

            band_rows = (rollout["a_type"] == TYPE_BAND) & rollout["has_band"]
            if bool(band_rows.any()):
                counts = torch.bincount(rollout["a_src"][band_rows], minlength=cat.num_bands)
                shares = counts.float() / counts.sum()
                used = shares > 0
                sample_entropy = float(-(shares[used] * shares[used].log()).sum())
                band_counts = {cat.band_ids[i]: int(counts[i]) for i in used.nonzero().flatten().tolist()}
                diversity_info = (
                    f"div_c={cur_band_diversity:.6g} div_kl={u_stats['band_diversity_loss']:.4f} "
                    f"mean_ent={u_stats['band_marginal_entropy']:.3f} "
                    f"mean_pmax={u_stats['band_max_prob']:.3f} "
                    if not is_warmup and cur_band_diversity > 0 else "div=off "
                )
                print(
                    f"[{tag}] BAND n={int(counts.sum())} used={int(used.sum())} "
                    f"max_share={float(shares.max()):.3f} sample_ent={sample_entropy:.3f} "
                    f"{diversity_info}"
                    f"counts={json.dumps(band_counts, ensure_ascii=False, sort_keys=True)}",
                    flush=True,
                )

            if args.save_every > 0 and upd % args.save_every == 0:
                save_checkpoint(model, args.out, extra={"update": upd, "modes": list(modes), "device": device})
            if args.eval_every > 0 and upd % args.eval_every == 0:
                _run_eval(f"EVAL@{upd:02d}", upd)

        save_checkpoint(model, args.out, extra={"update": args.updates, "modes": list(modes), "device": device})
        if args.eval_every <= 0 or args.updates % args.eval_every != 0:
            _run_eval("FINAL", args.updates)
    finally:
        if actor_pool is not None:
            actor_pool.close()


if __name__ == "__main__":
    main()
