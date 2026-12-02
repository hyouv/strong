"""Compress a frozen policy into a separately initialized, smaller student.

Collect teacher trajectories first, then mix in student trajectories and query
the teacher on those states too. Train masked, conditional forward KL on every
active action head plus teacher-value regression; there is no PPO objective.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from stronghold_sim import parse_solo_modes
from .bc import load_checkpoint, resolve_device, save_checkpoint
from .model import PolicyConfig, StrongholdPolicyNet, amp_autocast
from .ppo import DISTILL_HEADS, _REFERENCE_KEYS, distillation_kl
from .rollout import AsyncActorPool


STUDENT_CONFIG = PolicyConfig(d_model=128, n_heads=4, n_layers=3, dim_ff=368, dropout=0.0)
STUDENT_PRESETS = {
    "1m": (STUDENT_CONFIG, 1_000_000),
    "0.1m": (PolicyConfig(d_model=32, n_heads=4, n_layers=2, dim_ff=64, dropout=0.0), 100_000),
    "0.1m-loop4": (
        PolicyConfig(
            d_model=32,
            n_heads=4,
            n_layers=2,
            dim_ff=64,
            dropout=0.0,
            loop_steps=4,
            loop_mode="all",
            loop_input_inject=True,
            loop_step_emb=True,
            loop_norm=True,
        ),
        100_000,
    ),
    "10k": (PolicyConfig(d_model=4, n_heads=1, n_layers=2, dim_ff=56, dropout=0.0), 10_000),
}


def student_fraction(update: int, warmup: int, ramp: int, maximum: float) -> float:
    return maximum * min(1.0, max(0.0, (update - warmup) / ramp))


def scheduled_lr(update: int, updates: int, lr: float, lr_end: float, warmup_updates: int = 0) -> float:
    """Linear warmup from `lr_end` to `lr` (if enabled), followed by cosine decay to `lr_end`."""
    if warmup_updates <= 0:
        progress = (update - 1) / max(1, updates - 1)
        return lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * progress))
    w = min(warmup_updates, updates)
    if update <= w:
        return lr_end + (lr - lr_end) * (update / w)
    progress = (update - w) / max(1, updates - w)
    return lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * progress))


def stack_transitions(episodes: list, max_transitions: int) -> dict[str, torch.Tensor]:
    rows = [row for episode in episodes for row in episode]
    if not rows:
        raise RuntimeError("No transitions collected")
    if len(rows) > max_transitions:
        rows = random.sample(rows, max_transitions)
    return {
        key: (torch.stack([row[key] for row in rows]) if isinstance(rows[0][key], torch.Tensor)
              else torch.tensor([row[key] for row in rows]))
        for key in _REFERENCE_KEYS
    }


@torch.no_grad()
def label_teacher(teacher, batch, *, device, batch_size, amp_bf16):
    """Cache teacher targets once per update, independent of student architecture."""
    teacher.eval()
    targets = {"ref_" + key: [] for key, _, _ in DISTILL_HEADS}
    targets["teacher_value"] = []
    for start in range(0, len(batch["a_type"]), batch_size):
        mb = {k: v[start:start + batch_size].to(device) for k, v in batch.items()}
        with amp_autocast(device, amp_bf16):
            out = teacher.evaluate_batch(mb, return_dists=True)
        for key, _, _ in DISTILL_HEADS:
            targets["ref_" + key].append(out[key].float().cpu())
        targets["teacher_value"].append(out["value"].float().cpu())
    batch.update({k: torch.cat(v) for k, v in targets.items()})


def distill_update(student, optimizer, batch, *, device, epochs, batch_size, value_coef, amp_bf16):
    student.train()
    total_kl = total_value = total_grad_norm = 0.0
    seen = steps = 0
    n = len(batch["a_type"])
    for _ in range(epochs):
        order = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            mb = {k: v[idx].to(device) for k, v in batch.items()}
            with amp_autocast(device, amp_bf16):
                out = student.evaluate_batch(mb, return_dists=True)
            kl = distillation_kl(out, mb).mean()
            value_loss = F.mse_loss(out["value"].float(), mb["teacher_value"])
            loss = kl + value_coef * value_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite distillation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True))
            optimizer.step()
            total_kl += float(kl.detach()) * len(idx)
            total_value += float(value_loss.detach()) * len(idx)
            total_grad_norm += gnorm
            seen += len(idx)
            steps += 1
    return {
        "kl": total_kl / seen,
        "value_mse": total_value / seen,
        "grad_norm": total_grad_norm / max(1, steps),
        "transitions": n,
    }


def evaluate_student(pool, student, *, episodes, seed_start, device, amp_bf16):
    modes = list(parse_solo_modes("1-20"))
    ev = pool.evaluate_episodes(
        student, modes=modes, seeds=list(range(seed_start, seed_start + episodes)),
        deterministic=True, temperature=0.0, break_cycles=False, device=device, amp_bf16=amp_bf16,
    )
    # Reject incomplete validation so a simulator failure cannot improve best selection.
    if ev["sim_errors"] or ev["episodes"] != episodes:
        raise RuntimeError(f"Incomplete student evaluation: {ev['episodes']}/{episodes}, errors={ev['sim_errors']}")
    abyss_modes = [ev["by_mode"][f"mode_single_{i}"] for i in range(15, 21)]
    abyss_n = sum(m["episodes"] for m in abyss_modes)
    abyss_w = sum(round(m["win_rate"] * m["episodes"]) for m in abyss_modes)
    ev["abyss_episodes"] = abyss_n
    ev["abyss_wins"] = abyss_w
    ev["abyss_win_rate"] = abyss_w / abyss_n
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out-dir", required=True, help="New run directory; existing checkpoints are never overwritten")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--student-size", choices=tuple(STUDENT_PRESETS), default="1m",
                    help="Student parameter budget: 1m (996,781), 0.1m (99,325), 0.1m-loop4 (99,837), or 10k (9,889)")
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--episodes-per-update", type=int, default=120)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--teacher-batch-size", type=int, default=256)
    ap.add_argument("--max-transitions", type=int, default=32768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=3e-5)
    ap.add_argument("--lr-warmup-updates", type=int, default=0,
                    help="Linear LR warmup updates from lr_end to lr before cosine decay")
    ap.add_argument("--value-coef", type=float, default=0.1)
    ap.add_argument("--teacher-only-updates", type=int, default=20)
    ap.add_argument("--student-ramp-updates", type=int, default=180)
    ap.add_argument("--student-fraction", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=400)
    ap.add_argument("--eval-seed-start", type=int, default=900000000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    for key in ("updates", "episodes_per_update", "workers", "epochs", "batch_size", "teacher_batch_size",
                "max_transitions", "student_ramp_updates", "eval_every", "eval_episodes"):
        if getattr(args, key) < 1:
            ap.error(f"--{key.replace('_', '-')} must be positive")
    if args.eval_episodes % 20:
        ap.error("--eval-episodes must be a multiple of 20 (balanced L1–L20)")
    if not 0 <= args.student_fraction <= 1 or args.teacher_only_updates < 0:
        ap.error("Invalid student mixing schedule")
    if args.lr_warmup_updates < 0:
        ap.error("--lr-warmup-updates must be non-negative")
    for key in ("lr", "lr_end", "value_coef"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0 or (key != "value_coef" and value == 0):
            ap.error(f"Invalid --{key.replace('_', '-')}")
    # Keep rollout/retry blocks disjoint from the fixed validation seed block.
    if args.episodes_per_update >= 5000 or args.updates * 10000 + 1000000 >= args.eval_seed_start:
        ap.error("Training seed blocks overlap or are too close to validation seeds")
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        ap.error(f"Run directory is not empty: {out_dir}; choose a new RUN_ID")
    teacher_path = Path(args.teacher)
    if not teacher_path.is_file():
        ap.error(f"Teacher checkpoint not found: {teacher_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    # Freeze the teacher bytes so a concurrently running experiment cannot change this run.
    frozen = out_dir / "teacher.pt"
    for _ in range(5):
        before = teacher_path.stat()
        teacher_bytes = teacher_path.read_bytes()
        after = teacher_path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns):
            break
    else:
        raise RuntimeError("Teacher checkpoint changed while being read")
    frozen.write_bytes(teacher_bytes)
    teacher_sha = hashlib.sha256(teacher_bytes).hexdigest()
    del teacher_bytes
    teacher, _ = load_checkpoint(frozen, device=device, dropout_override=0.0)
    teacher.eval().requires_grad_(False)
    student_config, parameter_budget = STUDENT_PRESETS[args.student_size]
    student = StrongholdPolicyNet(config=student_config).to(device)
    params = sum(p.numel() for p in student.parameters())
    if params > parameter_budget:
        raise RuntimeError(f"Student exceeds {parameter_budget:,} parameter budget: {params}")
    teacher_params = sum(p.numel() for p in teacher.parameters())
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    manifest = {"arguments": vars(args), "student_config": student.cfg.to_dict(), "student_parameters": params,
                "student_size": args.student_size, "parameter_budget": parameter_budget,
                "teacher_parameters": teacher_params, "teacher_sha256": teacher_sha,
                "objective": "conditional forward KL(teacher || student) + teacher-value MSE",
                "selection": "ABYSS win rate, then overall win rate on fixed L1-20 validation seeds"}
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2))
    print(f"[INIT] teacher={teacher_params:,} student={params:,} cfg={student.cfg} device={device}", flush=True)
    modes = list(parse_solo_modes("1-20"))
    best_score = (-1.0, -1.0)
    started = time.monotonic()
    with AsyncActorPool(num_workers=args.workers) as pool:
        for update in range(1, args.updates + 1):
            fraction = student_fraction(update, args.teacher_only_updates, args.student_ramp_updates, args.student_fraction)
            student_n = round(args.episodes_per_update * fraction)
            teacher_n = args.episodes_per_update - student_n
            episodes = []
            rollout_stats = {}
            # Rotate the mode schedule between updates and across the two rollout sources.
            offset = (update - 1) * args.episodes_per_update
            for label, policy, count in (("teacher", teacher, teacher_n), ("student", student, student_n)):
                if not count:
                    continue
                schedule = [modes[(offset + i) % len(modes)] for i in range(count)]
                collected, stats = pool.collect_ppo_episodes(
                    policy, num_episodes=count, modes=modes, episode_modes=schedule,
                    seed_start=1000000 + (update - 1) * 10000 + (5000 if label == "student" else 0),
                    step_penalty=0.0, round_survive_bonus=0.0, lp_loss_penalty=0.0,
                    victory_reward=0.0, defeat_reward=0.0, sampling_temperature=1.0,
                    device=device, amp_bf16=args.amp_bf16,
                )
                episodes.extend(collected)
                rollout_stats[label] = stats
                offset += count
            batch = stack_transitions(episodes, args.max_transitions)
            del episodes, collected
            label_teacher(teacher, batch, device=device, batch_size=args.teacher_batch_size, amp_bf16=args.amp_bf16)
            lr = scheduled_lr(update, args.updates, args.lr, args.lr_end, args.lr_warmup_updates)
            for group in optimizer.param_groups:
                group["lr"] = lr
            stats = distill_update(student, optimizer, batch, device=device, epochs=args.epochs,
                                   batch_size=args.batch_size, value_coef=args.value_coef, amp_bf16=args.amp_bf16)
            del batch
            extra = {"update": update, "teacher_sha256": teacher_sha, "distillation": stats,
                     "student_parameters": params, "student_size": args.student_size, "modes": modes}
            record = {**extra, "lr": lr, "student_episode_fraction": student_n / args.episodes_per_update,
                      "rollouts": rollout_stats, "elapsed_sec": round(time.monotonic() - started, 2)}
            print(f"[DISTILL {update}/{args.updates}] KL={stats['kl']:.5f} value_mse={stats['value_mse']:.5f} "
                  f"gnorm={stats['grad_norm']:.2f} transitions={stats['transitions']} "
                  f"student_eps={student_n}/{args.episodes_per_update} lr={lr:.2e}", flush=True)
            if update % args.eval_every == 0 or update == args.updates:
                ev = evaluate_student(pool, student, episodes=args.eval_episodes, seed_start=args.eval_seed_start,
                                      device=device, amp_bf16=args.amp_bf16)
                extra["eval"] = record["eval"] = ev
                print(f"[EVAL@{update}] student T=0 all={ev['win_rate']:.2%} n={ev['episodes']} "
                      f"abyss={ev['abyss_win_rate']:.2%} n={ev['abyss_episodes']} "
                      f"hid={ev.get('hidden_clear_rate', 0.0):.2%} fr={ev.get('forced_readies', 0)}", flush=True)
                score = (ev["abyss_win_rate"], ev["win_rate"])
                if score > best_score:
                    best_score = score
                    save_checkpoint(student, out_dir / "best.pt.tmp", extra)
                    (out_dir / "best.pt.tmp").replace(out_dir / "best.pt")
                    print(f"[BEST] {out_dir / 'best.pt'}", flush=True)
            save_checkpoint(student, out_dir / "last.pt.tmp", extra)
            (out_dir / "last.pt.tmp").replace(out_dir / "last.pt")
            with (out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
    print(f"[DONE] best={out_dir / 'best.pt'} last={out_dir / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
