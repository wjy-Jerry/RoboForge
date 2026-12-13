"""Paired CPU rollouts with the original holdout protocol and scene."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
from time import perf_counter_ns, process_time_ns

import mujoco
import numpy as np
import psutil
import torch

from .data import file_hash, write_json
from .export_onnx import RELEASE_CHECKPOINT
from .ort_waypoint import OrtWaypointActor
from .vision_eval import EvaluationScene, Trial, rollout
from .vision_scene import PROFILES
from .vision_waypoint import WaypointActor


def percentiles(samples):
    if not samples:
        return {}
    return {f"p{p}_ms": float(np.percentile(samples, p)) / 1e6 for p in (50, 95, 99)}


def compare(checkpoint, model, library, protocol, output, repeats):
    if file_hash(checkpoint) != RELEASE_CHECKPOINT:
        raise ValueError("Checkpoint differs from the frozen release")
    torch.set_num_threads(1)
    cases = [Trial(**case) for case in json.loads(protocol.read_text(encoding="utf-8"))["cases"]]
    output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    timing = {name: [] for name in ("pytorch", "ort_cpp")}
    rows = []
    parity = []
    with ExitStack() as stack:
        legacy = WaypointActor(checkpoint)
        native = stack.enter_context(OrtWaypointActor(model, library))
        actors = {"pytorch": legacy, "ort_cpp": native}
        scenes = {geo: stack.enter_context(EvaluationScene(geo))
                  for geo in sorted({PROFILES[case.profile].geometry for case in cases})}
        for trial in cases:
            scene = scenes[PROFILES[trial.profile].geometry]
            calibration = scene.prepare(trial)
            rgb, depth, proprio = scene.sensors()
            observation = rgb, depth, proprio, trial.task, calibration
            results = {}
            for name, actor in actors.items():
                try:
                    results[name] = actor.propose(*observation)
                except ValueError:
                    results[name] = None
            both_visible = all(result is not None for result in results.values())
            parity.append(dict(seed=trial.seed, both_visible=both_visible,
                               agree_on_localization=all(result is None for result in results.values())
                               or both_visible,
                               max_arm_delta=float(np.max(np.abs(results["pytorch"][:, :7] -
                                                               results["ort_cpp"][:, :7])))
                               if both_visible else None,
                               gripper_equal=bool(np.array_equal(results["pytorch"][:, 7],
                                                                 results["ort_cpp"][:, 7]))
                               if both_visible else None))
            for repeat in range(repeats):
                order = tuple(actors) if repeat % 2 == 0 else tuple(reversed(actors))
                for name in order:
                    if results[name] is not None:
                        started = perf_counter_ns()
                        actors[name].propose(*observation)
                        timing[name].append(perf_counter_ns() - started)

            for name, actor in actors.items():
                started, cpu_started = perf_counter_ns(), process_time_ns()
                row = rollout(scene, trial, actor)
                wall_ns, cpu_ns = perf_counter_ns() - started, process_time_ns() - cpu_started
                rows.append(dict(row, backend=name, elapsed_ns=wall_ns, cpu_ns=cpu_ns,
                                 rss_bytes=process.memory_info().rss))
    with (output / "rollouts.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(output / "timings.json", timing)
    write_json(output / "parity.json", parity)
    summary = {}
    for backend in timing:
        selection = [row for row in rows if row["backend"] == backend]
        summary[backend] = dict(samples=len(timing[backend]), successes=sum(row["success"] for row in selection),
                                n=len(selection), inference=percentiles(timing[backend]),
                                rollout_prediction=percentiles([ns for row in selection
                                                                for ns in row["inference_ns"]]),
                                mean_cpu_percent=100 * sum(row["cpu_ns"] for row in selection) /
                                sum(row["elapsed_ns"] for row in selection),
                                observed_process_max_rss_bytes=max(row["rss_bytes"] for row in selection))
    write_json(output / "summary.json", dict(results=summary, platform=platform.platform(),
               pytorch=str(torch.__version__), mujoco=mujoco.__version__, model_sha256=file_hash(model),
               checkpoint_sha256=file_hash(checkpoint), protocol_sha256=file_hash(protocol),
               rss_scope="one shared Python process containing both runtimes"))
    if any(not row["agree_on_localization"] or
           (row["both_visible"] and (not row["gripper_equal"] or row["max_arm_delta"] > 1e-5))
           for row in parity):
        raise RuntimeError("Waypoint backend parity exceeded the threshold")
    if any(a["success"] != b["success"] or a["reason"] != b["reason"]
           for a, b in zip(rows[::2], rows[1::2])):
        raise RuntimeError("Paired outcome differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "model", "library", "protocol", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    compare(**vars(args))
