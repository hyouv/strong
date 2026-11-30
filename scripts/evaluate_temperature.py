"""Compare greedy, opening-only sampling, and full-game sampling on one checkpoint.

Run with PYTHONPATH=. python scripts/evaluate_temperature.py --checkpoint ...
The existing evaluation guardrails remain active; cycle breaking and training-only
opening masks are disabled. Results include per-seed outcomes and opening counts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from stronghold_rl.bc import load_checkpoint
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import CHOICE_OFFSET, TYPE_BAND, TYPE_BOND_GROUP, TYPE_INFO_READY
from stronghold_rl.rollout import AsyncActorPool


class OutcomePool(AsyncActorPool):
    """Observe completion events without changing rollout behavior."""

    def clear_outcomes(self):
        self.outcomes = {}
        self.errors = {}

    def _poll_messages(self, *args, **kwargs):
        observations, events = super()._poll_messages(*args, **kwargs)
        for event in events:
            if event[0] == "done":
                self.outcomes[event[2]] = {
                    "win": bool(event[3]), "rounds": event[4], "steps": event[6],
                    "boss": event[14], "boss_damage": event[15],
                }
            elif event[0] == "error":
                self.errors[event[2]] = str(event[3])
        return observations, events


class TemperaturePolicy:
    """Apply temperature only where requested, preserving input/output row order."""

    def __init__(self, model, scope, temperature, catalog):
        self.model = model
        self.scope = scope
        self.temperature = temperature
        self.catalog = catalog
        self.bands = Counter()
        self.groups = Counter()

    def eval(self):
        self.model.eval()
        return self

    def act_batch_tensors(self, cat_ids, cont_feats, valid_mask, mask_specs, **kwargs):
        opening = [bool(s.type_mask_bytes[TYPE_BAND] or s.type_mask_bytes[TYPE_BOND_GROUP])
                   for s in mask_specs]
        stochastic = [self.scope == "full" or (self.scope == "opening" and op)
                      for op in opening]
        keys = ("a_type", "a_src", "a_tgt", "a_opt")
        output = {key: [None] * len(mask_specs) for key in keys}
        for sample in (False, True):
            indices = [i for i, flag in enumerate(stochastic) if flag == sample]
            if not indices:
                continue
            result = self.model.act_batch_tensors(
                cat_ids[indices], cont_feats[indices], valid_mask[indices],
                [mask_specs[i] for i in indices], deterministic=not sample,
                temperature=self.temperature if sample else 0.0, device=kwargs["device"],
            )
            for j, i in enumerate(indices):
                for key in keys:
                    output[key][i] = result[key][j]
        for i, spec in enumerate(mask_specs):
            kind, source = output["a_type"][i], output["a_src"][i]
            if kind == TYPE_BAND:
                self.bands[self.catalog.band_ids[source]] += 1
            if spec.type_mask_bytes[TYPE_BOND_GROUP]:
                if kind == TYPE_BOND_GROUP:
                    self.groups[str(source - CHOICE_OFFSET)] += 1
                elif kind == TYPE_INFO_READY:
                    self.groups["0"] += 1
        return output


def wilson(wins, n):
    if not n:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [center - radius, center + radius]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed-start", type=int, default=2700000)
    parser.add_argument("--sampling-seed", type=int, default=271828)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--modes", default="5,6,7,8")
    parser.add_argument("--temperatures", default="0.1,0.3,0.6,1.0")
    parser.add_argument("--scopes", default="opening,full")
    args = parser.parse_args()
    temperatures = [float(t) for t in args.temperatures.split(",")]
    scopes = args.scopes.split(",")
    if any(t <= 0 or not np.isfinite(t) for t in temperatures):
        parser.error("Temperatures must be positive and finite")
    if set(scopes) - {"opening", "full"} or args.episodes < 1:
        parser.error("Use opening/full scopes and at least one episode")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    catalog = get_catalog()
    # Load exactly the bytes recorded by the hash, even if the source is replaced.
    data = Path(args.checkpoint).read_bytes()
    torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    with tempfile.TemporaryDirectory(prefix="temperature-eval-") as directory:
        snapshot = Path(directory) / "frozen.pt"
        snapshot.write_bytes(data)
        model, extra = load_checkpoint(snapshot, catalog=catalog, device=args.device, dropout_override=0.0)
    modes = [f"mode_single_{m}" for m in args.modes.split(",")]
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    result = {
        "checkpoint": args.checkpoint, "sha256": hashlib.sha256(data).hexdigest(),
        "update": extra.get("update"), "model_config": model.cfg.to_dict(),
        "arguments": vars(args), "modes": modes, "opening_masks": False,
        "break_cycles": False, "max_prep_steps": 80, "max_total_steps": 3000,
        "sampling_note": "Fixed torch RNG seed per condition; asynchronous batching can alter RNG consumption.",
        "conditions": {},
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        temporary.replace(target)

    print("SNAPSHOT", json.dumps({k: v for k, v in result.items() if k != "conditions"}), flush=True)
    conditions = [("greedy", "greedy", 0.0)] + [
        (f"{scope}_T{temperature:g}", scope, temperature)
        for scope in scopes for temperature in temperatures
    ]
    with OutcomePool(num_workers=min(args.workers, args.episodes), min_batch=16, batch_timeout_ms=2.0) as pool:
        for name, scope, temperature in conditions:
            torch.manual_seed(args.sampling_seed)
            torch.cuda.manual_seed_all(args.sampling_seed)
            policy = TemperaturePolicy(model, scope, temperature, catalog)
            pool.clear_outcomes()
            metrics = pool.evaluate_episodes(
                policy, modes=modes, seeds=seeds, deterministic=True, temperature=0.0,
                break_cycles=False, device=args.device,
            )
            rows = [{"episode": i, "seed": seeds[i], "mode": modes[i % len(modes)], **outcome}
                    for i, outcome in sorted(pool.outcomes.items())]
            wins = sum(r["win"] for r in rows)
            assert len(rows) == metrics["episodes"]
            assert abs(wins / max(1, len(rows)) - metrics["win_rate"]) < 1e-9
            entry = {"scope": scope, "temperature": temperature, "wins": wins,
                     "win_rate_ci95": wilson(wins, len(rows)), "metrics": metrics,
                     "band_counts": dict(policy.bands.most_common()),
                     "band_unique_count": len(policy.bands), "group_counts": dict(policy.groups),
                     "outcomes": rows, "errors": pool.errors}
            result["conditions"][name] = entry
            if name != "greedy":
                baseline = {r["seed"]: r["win"] for r in result["conditions"]["greedy"]["outcomes"]}
                differences = [int(r["win"]) - int(baseline[r["seed"]]) for r in rows if r["seed"] in baseline]
                mean = float(np.mean(differences))
                se = float(np.std(differences, ddof=1) / len(differences) ** 0.5) if len(differences) > 1 else 0.0
                entry["paired_vs_greedy"] = {
                    "n": len(differences), "win_rate_delta": mean,
                    "delta_ci95_normal": [mean - 1.96 * se, mean + 1.96 * se],
                    "gained_wins": differences.count(1), "lost_wins": differences.count(-1),
                }
            save()
            print("RESULT", name, json.dumps({k: v for k, v in entry.items() if k not in {"outcomes", "errors"}}), flush=True)
    result["complete"] = True
    save()
    print("SAVED", target, flush=True)


if __name__ == "__main__":
    main()
