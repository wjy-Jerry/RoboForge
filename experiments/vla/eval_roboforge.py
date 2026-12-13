"""Compare policies on the existing fixed RoboForge cases and success verifier."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import json
from math import sqrt
from pathlib import Path

import torch

from roboforge.data import file_hash, write_json
from roboforge.vision_act import ACTActor
from roboforge.vision_demo import record_actor
from roboforge.vision_eval import EvaluationScene, FAULT_TICKS, HORIZON, Trial, rollout, summarize
from roboforge.vision_scene import PROFILES, STRIDE
from roboforge.vision_train import Actor
from roboforge.vision_waypoint import WaypointActor


def stats(rows):
    summary = summarize(rows)
    n, p = summary["n"], summary["task_success_rate"]
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    summary["wilson_95"] = [max(0.0, center - margin), min(1.0, center + margin)]
    summary["failure_reasons"] = Counter(row["reason"] for row in rows if not row["success"])
    return summary


def evaluate(args):
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    cases = [Trial(**case) for case in protocol["cases"]]
    args.output.mkdir(parents=True, exist_ok=False)
    if args.policy == "act":
        actor = ACTActor(args.checkpoint, args.device, args.execution_steps)
        checkpoint_hashes = {p.name: file_hash(p) for p in args.checkpoint.iterdir() if p.is_file()}
    elif args.policy == "expert":
        actor, checkpoint_hashes = None, {}
    else:
        actor_type = Actor if args.policy == "state" else WaypointActor
        actor = actor_type(args.checkpoint, args.device)
        checkpoint_hashes = {args.checkpoint.name: file_hash(args.checkpoint)}
    write_json(args.output / "protocol.json", dict(
        suite="RoboForge online holdout", cases=[asdict(case) for case in cases],
        policy=args.policy, checkpoint_sha256=checkpoint_hashes, horizon=HORIZON,
        intervention_ticks=FAULT_TICKS, stride=STRIDE, device=args.device, torch=torch.__version__,
        execution_steps=args.execution_steps if args.policy == "act" else None,
        predicted_chunk=actor.policy.config.chunk_size if args.policy == "act" else None,
    ))
    rows = []
    with ExitStack() as stack, (args.output / "rollouts.jsonl").open("w", encoding="utf-8") as stream:
        scenes = {}
        for case in cases:
            geometry = PROFILES[case.profile].geometry
            if geometry not in scenes:
                scenes[geometry] = stack.enter_context(EvaluationScene(geometry))
            if args.policy == "act":
                actor.reset()
            row = rollout(scenes[geometry], case, actor)
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    groups = {(case.profile, case.fault) for case in cases}
    result = dict(all=stats(rows), scenarios={
        f"{profile}/{fault}": stats([r for r in rows if (r["profile"], r["fault"]) == (profile, fault)])
        for profile, fault in sorted(groups)},
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == "cuda" else None)
    write_json(args.output / "summary.json", result)
    print(f"{args.output.name}: {result['all']['successes']}/{len(cases)}", flush=True)
    if args.demo:
        actor.reset()
        record_actor(actor, args.output / "demo", cases[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", choices=("expert", "state", "waypoint", "act"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--execution-steps", default=1, type=int)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.policy == "expert"):
        parser.error("loading a checkpoint is required for a learned policy")
    if args.demo and args.policy != "act":
        parser.error("--demo requires ACT")
    evaluate(args)
