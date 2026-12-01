"""Per-boss greedy evaluation with identical seeds across checkpoints.

Example (compare the original model, the boss_17 specialist and a distilled student on boss_17):
    PYTHONPATH=. python scripts/evaluate_by_boss.py --device cuda:0 --modes tier4 --episodes 240 \
        --ckpt checkpoints/orig.pt --ckpt checkpoints/boss17_run01_abyss_best.pt --ckpt checkpoints/distill_x_abyss_best.pt

`--bosses all` evaluates every boss in the selected modes' pools (one block of --episodes each) to check
for regressions on the other bosses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stronghold_rl.bc import evaluate_policy_solo, load_checkpoint, resolve_device
from stronghold_rl.catalog import get_catalog
from stronghold_rl.rollout import AsyncActorPool
from stronghold_sim import parse_solo_modes


def resolve_bosses(spec: str, modes: tuple[str, ...], catalog) -> list[str]:
    pool = sorted({bid for m in modes for bid, _ in catalog.mode_boss_weights.get(m, ())})
    if spec.strip() == "all":
        return pool
    bosses = [b.strip() for b in spec.split(",") if b.strip()]
    unknown = sorted(set(bosses) - set(pool))
    if not bosses or unknown:
        raise ValueError(f"Unknown or empty --bosses {spec!r}; available for these modes: {pool}")
    return bosses


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", action="append", required=True, help="Checkpoint path; repeat to compare several")
    parser.add_argument("--modes", default="tier4", help="Solo mode preset or list (tier3=hard, tier4=abyss)")
    parser.add_argument("--bosses", default="boss_17", help="Comma-separated boss ids or 'all'")
    parser.add_argument("--episodes", type=int, default=240, help="Episodes per boss (spread round-robin over modes)")
    parser.add_argument("--seed-start", type=int, default=39000)
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-amp-bf16", action="store_true")
    parser.add_argument("--break-cycles", action="store_true", help="Enable the greedy cycle breaker (off in training evals)")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.workers < 1:
        parser.error("--episodes and --workers must be positive")

    modes = parse_solo_modes(args.modes)
    catalog = get_catalog()
    bosses = resolve_bosses(args.bosses, modes, catalog)
    device = resolve_device(args.device)
    seeds = [args.seed_start + i for i in range(args.episodes)]
    results: dict[str, dict[str, dict]] = {}
    with AsyncActorPool(num_workers=args.workers) as pool:
        for ckpt in args.ckpt:
            model, _ = load_checkpoint(ckpt, catalog=catalog, device=device, dropout_override=0.0)
            results[ckpt] = {}
            for boss in bosses:
                ev = evaluate_policy_solo(
                    model,
                    modes=modes,
                    seeds=seeds,
                    episode_boss_ids=[boss] * len(seeds),
                    num_workers=args.workers,
                    deterministic=True,
                    break_cycles=args.break_cycles,
                    device=device,
                    catalog=catalog,
                    pool=pool,
                    amp_bf16=not args.no_amp_bf16,
                )
                results[ckpt][boss] = {k: ev[k] for k in ("episodes", "win_rate", "hidden_clear_rate", "avg_rounds_passed", "sim_errors")}
                results[ckpt][boss]["by_mode_win_rate"] = {m: v["win_rate"] for m, v in ev.get("by_mode", {}).items()}
                print(f"{Path(ckpt).name:48s} {boss:9s} win={ev['win_rate']*100:5.1f}% "
                      f"hid={ev['hidden_clear_rate']*100:5.1f}% rounds={ev['avg_rounds_passed']:.2f} n={ev['episodes']}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"modes": list(modes), "seeds": [seeds[0], seeds[-1]], "results": results}, indent=2))


if __name__ == "__main__":
    main()
