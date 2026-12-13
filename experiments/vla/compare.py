"""Pair each rollout by scenario and bootstrap scenario-level differences."""

import argparse
import json
from pathlib import Path

import numpy as np

from roboforge.data import write_json


SEEDS = (7, 17, 27)


def load(directory):
    with (directory / "rollouts.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if [(r["profile"], r["fault"], r["seed"], r["task"]) for r in rows] != [
        (r["profile"], r["fault"], r["seed"], r["task"]) for r in protocol["cases"]
    ]:
        raise ValueError(f"Missing or misordered rollout cases in {directory}")
    return rows


def compare(root):
    rows = load(root / "expert")
    cases = [(row["profile"], row["fault"], row["seed"], row["task"]) for row in rows]
    groups = {}
    for index, (profile, fault, _, _) in enumerate(cases):
        groups.setdefault((profile, fault), []).append(index)

    random = np.random.default_rng(1213)
    sample = np.concatenate([random.choice(group, size=(10000, len(group)), replace=True)
                             for group in groups.values()], axis=1)

    def successes(name):
        rollout = load(root / name)
        if [(r["profile"], r["fault"], r["seed"], r["task"]) for r in rollout] != cases:
            raise ValueError(f"Cases are not matched for {name}")
        return np.array([r["success"] for r in rollout], dtype=float)

    closed = np.stack([successes(f"act-{seed}-k1") for seed in SEEDS])
    chunk_open = np.stack([successes(f"act-{seed}-k10") for seed in SEEDS])
    states = np.stack([successes(f"state-matched-{seed}") for seed in SEEDS])
    comparisons = {
        "act_k1_minus_k10": closed - chunk_open,
        "act_k1_minus_waypoint": closed - successes("waypoint-7"),
        "act_k1_minus_state": closed - states,
        "act_k1_minus_expert": closed - successes("expert"),
    }
    result = {}
    for name, differences in comparisons.items():
        per_case = differences.mean(axis=0)
        result[name] = dict(diff=float(per_case.mean()), by_seed=differences.mean(axis=1).tolist(),
                            paired_stratified_bootstrap_95=np.quantile(per_case[sample].mean(axis=1), [.025, .975]).tolist())
    return dict(n_scenarios=len(rows), training_seeds=SEEDS, bootstrap_replicates=len(sample),
                statistical_unit="scenario conditional on the trained seeds", comparisons=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, compare(args.evaluation))
