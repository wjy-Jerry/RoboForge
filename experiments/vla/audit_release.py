"""Audit the frozen demonstrations and archived online rollout matrix."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from roboforge.data import file_hash, write_json
from roboforge.vision_data import validate


def audit(dataset, evidence):
    manifest = validate(dataset)
    episodes = manifest["episodes"]
    protocol = json.loads((evidence / "protocol.json").read_text(encoding="utf-8"))
    with gzip.open(evidence / "rollouts.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    expected = {(variant, case["seed"]) for variant in protocol["variants"] for case in protocol["cases"]}
    actual = [(row["variant"], row["seed"]) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Archived rollouts do not match the fixed protocol")
    if {row["seed"] for row in episodes} & {row["seed"] for row in rows}:
        raise ValueError("Demonstration seeds overlap archived online rollout seeds")
    splits = {}
    for name in ("train", "validation", "test"):
        split = [row for row in episodes if row["split"] == name]
        splits[name] = dict(episodes=len(split), frames=sum(row["frames"] for row in split),
                            failures=sum(not row["success"] for row in split), seeds=[row["seed"] for row in split])
    return dict(
        episodes=len(episodes), frames=sum(row["frames"] for row in episodes),
        dataset_manifest_sha256=file_hash(dataset / "manifest.json"),
        source_dt_s=manifest["stride"] * manifest["tick_s"],
        splits=splits,
        episode_failure_reasons=Counter(row["reason"] for row in episodes if not row["success"]),
        historical_rollouts=len(rows), historical_variants=len(protocol["variants"]),
        historical_cases=len(protocol["cases"]),
        historical_failure_reasons=Counter(row["reason"] for row in rows if not row["success"]),
        historical_rollouts_sha256=file_hash(evidence / "rollouts.jsonl.gz"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.dataset, args.evidence))
