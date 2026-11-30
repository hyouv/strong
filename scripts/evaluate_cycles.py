"""Compare greedy cycle breakers and optional full-game T=1 sampling.

Run with PYTHONPATH=. python scripts/evaluate_cycles.py --checkpoint ... --output ...
Greedy conditions use no sampling except for the stochastic breaker's own escapes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from stronghold_rl.bc import load_checkpoint
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import TYPE_BAND
from stronghold_rl.rollout import AsyncActorPool


class ObservedPool(AsyncActorPool):
    def reset_observations(self):
        self.outcomes = {}
        self.errors = {}
        self.counts = defaultdict(Counter)

    def _poll_messages(self, *args, **kwargs):
        observations, events = super()._poll_messages(*args, **kwargs)
        for ob in observations:
            counts = self.counts[ob.ep_id]
            counts["forced_readies"] += ob.forced_delta
            counts["cycle_breaks"] += ob.cycle_delta
            counts["sampled_actions"] += int(not ob.deterministic)
        for ev in events:
            if ev[0] == "done":
                counts = self.counts[ev[2]]
                counts["forced_readies"] += ev[7]
                counts["cycle_breaks"] += ev[10]
                self.outcomes[ev[2]] = {
                    "win": bool(ev[3]), "rounds": ev[4], "steps": ev[6],
                    "step_limit_reached": bool(ev[13]), "boss": ev[14],
                    "boss_damage": ev[15], **counts,
                }
            elif ev[0] == "error":
                self.errors[ev[2]] = str(ev[3])
        return observations, events


class ObservedPolicy:
    def __init__(self, model, catalog, *, require_greedy=False):
        self.model, self.catalog = model, catalog
        self.require_greedy = require_greedy
        self.bands = Counter()

    def eval(self):
        self.model.eval()
        return self

    def act_batch_tensors(self, *args, **kwargs):
        # Preserve the pool's deterministic/temperature flags, including escapes.
        if self.require_greedy:
            assert kwargs["deterministic"] and kwargs["temperature"] <= 0.0
        output = self.model.act_batch_tensors(*args, **kwargs)
        for kind, source in zip(output["a_type"], output["a_src"]):
            if kind == TYPE_BAND:
                self.bands[self.catalog.band_ids[source]] += 1
        return output


def paired_difference(baseline, treatment):
    base = {r["seed"]: r["win"] for r in baseline}
    differences = [int(r["win"]) - int(base[r["seed"]])
                   for r in treatment if r["seed"] in base]
    mean = float(np.mean(differences)) if differences else 0.0
    se = float(np.std(differences, ddof=1) / len(differences) ** 0.5) if len(differences) > 1 else 0.0
    return {"n": len(differences), "win_rate_delta": mean,
            "delta_ci95_normal": [mean - 1.96 * se, mean + 1.96 * se],
            "gained_wins": differences.count(1), "lost_wins": differences.count(-1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed-groups", default="9000:64,2800000:256")
    parser.add_argument("--sampling-seed", type=int, default=271828)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--modes", default="1,2,3,4")
    parser.add_argument("--conditions", default="off,on,deterministic")
    parser.add_argument("--baseline-json", help="Compare against a completed matching earlier run")
    args = parser.parse_args()
    groups = [tuple(map(int, group.split(":"))) for group in args.seed_groups.split(",")]
    if any(len(group) != 2 or group[1] < 1 for group in groups) or args.workers < 1:
        parser.error("Expected START:COUNT seed groups and positive worker count")
    conditions = args.conditions.split(",")
    if len(conditions) != len(set(conditions)) or set(conditions) - {"off", "on", "deterministic", "sampled"}:
        parser.error("Conditions must be unique entries from off,on,deterministic,sampled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    catalog = get_catalog()
    data = Path(args.checkpoint).read_bytes()
    torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    with tempfile.TemporaryDirectory(prefix="cycle-eval-") as directory:
        snapshot = Path(directory) / "frozen.pt"
        snapshot.write_bytes(data)
        model, extra = load_checkpoint(snapshot, catalog=catalog, device=args.device, dropout_override=0.0)
    model.eval()
    modes = [f"mode_single_{m}" for m in args.modes.split(",")]
    result = {
        "checkpoint": args.checkpoint, "sha256": hashlib.sha256(data).hexdigest(),
        "update": extra.get("update"), "model_config": model.cfg.to_dict(),
        "arguments": vars(args), "modes": modes, "opening_masks": False,
        "max_prep_steps": 80, "max_total_steps": 3000,
        "sampling_note": "on samples cycle escapes at T=0.7; sampled uses T=1 throughout with no cycle breaker; off/deterministic never sample. Asynchronous batching can alter RNG consumption and floating-point rounding.",
        "deterministic_rule": "At 4 previous visits mask tried MOVE/FREEZE actions; at 6 mask MOVE/FREEZE types if alternatives exist; at 8 force legal READY. Always argmax.",
        "groups": {},
    }
    rollout_path = Path(sys.modules[AsyncActorPool.__module__].__file__)
    result["rollout_code"] = {"path": str(rollout_path), "sha256": hashlib.sha256(rollout_path.read_bytes()).hexdigest()}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        parser.error(f"Refusing to overwrite existing output: {target}")
    baseline = None
    if args.baseline_json:
        baseline = json.loads(Path(args.baseline_json).read_text())
        for key in ("sha256", "modes", "opening_masks", "max_prep_steps", "max_total_steps"):
            if baseline[key] != result[key]:
                parser.error(f"Baseline mismatch: {key}")
        if not baseline.get("complete"):
            parser.error("Baseline run is incomplete")
        result["baseline_json"] = args.baseline_json

    def save():
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        temporary.replace(target)

    print("SNAPSHOT", json.dumps(result), flush=True)
    with ObservedPool(num_workers=min(args.workers, max(n for _, n in groups)),
                      min_batch=16, batch_timeout_ms=2.0) as pool:
        for start, count in groups:
            group = result["groups"][f"{start}:{count}"] = {}
            seeds = list(range(start, start + count))
            for name in conditions:
                enabled = name in {"on", "deterministic"}
                greedy = name != "sampled"
                temperature = 0.0 if greedy else 1.0
                torch.manual_seed(args.sampling_seed)
                torch.cuda.manual_seed_all(args.sampling_seed)
                policy = ObservedPolicy(model, catalog, require_greedy=name in {"off", "deterministic"})
                pool.reset_observations()
                cpu_rng_before = torch.get_rng_state()
                cuda_rng_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                print("START", start, count, name, flush=True)
                metrics = pool.evaluate_episodes(
                    policy, modes=modes, seeds=seeds, deterministic=greedy, temperature=temperature,
                    break_cycles=enabled, device=args.device,
                    cycle_break_mode="deterministic" if name == "deterministic" else "stochastic",
                )
                rng_unchanged = torch.equal(cpu_rng_before, torch.get_rng_state()) and all(
                    torch.equal(before, after) for before, after in zip(
                        cuda_rng_before, torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    )
                )
                rows = [{"episode": i, "seed": seeds[i], "mode": modes[i % len(modes)], **outcome}
                        for i, outcome in sorted(pool.outcomes.items())]
                wins = sum(r["win"] for r in rows)
                assert len(rows) == metrics["episodes"]
                assert abs(wins / max(1, len(rows)) - metrics["win_rate"]) < 1e-9
                for key in ("forced_readies", "cycle_breaks"):
                    assert sum(r[key] for r in rows) == metrics[key]
                if name in {"off", "deterministic"}:
                    assert sum(r["sampled_actions"] for r in rows) == 0
                    assert rng_unchanged, "Greedy inference unexpectedly consumed PyTorch RNG"
                entry = {"break_cycles": enabled, "deterministic": greedy, "temperature": temperature,
                         "wins": wins, "metrics": metrics,
                         "band_counts": dict(policy.bands.most_common()), "outcomes": rows,
                         "errors": pool.errors, "torch_rng_unchanged": rng_unchanged}
                group[name] = entry
                references = dict(baseline["groups"].get(f"{start}:{count}", {})) if baseline else {}
                references.update(group)
                for reference_name, reference in references.items():
                    if reference_name == name:
                        continue
                    assert [(r["seed"], r["mode"]) for r in reference["outcomes"]] == [(r["seed"], r["mode"]) for r in rows]
                    entry[f"paired_vs_{reference_name}"] = paired_difference(reference["outcomes"], rows)
                save()
                print("RESULT", start, count, name,
                      json.dumps({k: v for k, v in entry.items() if k not in {"outcomes", "errors"}}), flush=True)
    result["complete"] = True
    save()
    print("SAVED", target, flush=True)


if __name__ == "__main__":
    main()
