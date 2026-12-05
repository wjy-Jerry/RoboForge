"""Collect synchronized RGB-D demonstrations without changing the v0.1 schema."""

from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import file_hash, write_json
from .runtime import PHASES, STATE_SIZE, RobotSkills, Sort
from .sim import COLORS
from .vision_scene import IMAGE_SIZE, PROFILES, STRIDE, TASKS, VisionScene

SCHEMA = "roboforge/vision-v1"
SCHEDULE = (
    ("train-fixed", 30000, 64), ("train-random-box", 31000, 32),
    ("train-random-cylinder", 32000, 16), ("train-random-rectangle", 32500, 32), ("validation", 33000, 16),
    ("test-position", 34000, 8), ("test-appearance", 35000, 8),
    ("test-camera", 36000, 8), ("test-dynamics", 37000, 8),
)


class VisionRecorder:
    def __init__(self):
        self.rows = []

    def __call__(self, sim, state, action, _color, phase):
        if sim.steps % STRIDE:
            return
        rgb, depth, proprio = sim.sensors()
        self.rows.append((sim.steps, rgb.copy(), depth.copy(), proprio,
                          sim.data.ctrl.astype(np.float32), np.asarray(action, dtype=np.float32),
                          state.copy(), PHASES.index(phase)))

    def save(self, destination: Path) -> None:
        ticks, rgb, depth, proprio, previous, action, oracle, phase = map(np.asarray, zip(*self.rows))
        with destination.open("wb") as stream:
            np.savez_compressed(stream, tick=ticks, rgb=rgb, depth_m=depth, proprio=proprio,
                                previous=previous, action=action, oracle=oracle, phase=phase)


def collect(root: Path, smoke: bool = False) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    items = []
    started = perf_counter()
    with ExitStack() as stack:
        scenes = {}
        for profile, seed_base, count in SCHEDULE:
            geometry = PROFILES[profile].geometry
            if geometry not in scenes:
                scenes[geometry] = stack.enter_context(VisionScene(geometry))
            sim = scenes[geometry]
            failures = 0
            for offset in range(min(count, 2) if smoke else count):
                seed = seed_base + offset
                task = offset % 2
                config = sim.configure(profile, seed, task)
                recorder = VisionRecorder()
                inject = offset == count - 1 and profile in ("train-fixed", "train-random-box")
                color = COLORS[task]
                result = RobotSkills(sim, observer=recorder).execute(Sort(color), sim.object_xyz(color), slip=inject)
                failures += int(not result.success)
                name = f"episode-{seed}.npz"
                recorder.save(root / name)
                items.append(dict(seed=seed, split=PROFILES[profile].split, profile=profile, config=config, file=name,
                                  sha256=file_hash(root / name), task=task, instruction=TASKS[task],
                                  frames=len(recorder.rows), success=result.success, reason=result.reason,
                                  collision_ticks=sim.collision_steps, perturbation="grasp-slip" if inject else "none"))
            print(f"{profile}: {min(count, 2) if smoke else count} episodes, {failures} failures", flush=True)
    manifest = dict(schema=SCHEMA, stride=STRIDE, tick_s=0.024, episodes=items,
                    collection_wall_s=perf_counter() - started)
    write_json(root / "manifest.json", manifest)
    validate(root)
    return manifest


def manifest_at(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported vision dataset schema")
    return manifest


def validate(root: Path) -> dict:
    manifest = manifest_at(root)
    entries = manifest["episodes"]
    if len({row["seed"] for row in entries}) != len(entries):
        raise ValueError("Episode seeds must be disjoint")
    if {row["split"] for row in entries} != {"train", "validation", "test"}:
        raise ValueError("Expected three splits")
    for row in entries:
        if PROFILES[row["profile"]].split != row["split"] or row["instruction"] != TASKS[row["task"]]:
            raise ValueError("Episode profile or task does not match its split")
        path = root / row["file"]
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Dataset hash mismatch for {path.name}")
        n = row["frames"]
        with np.load(path, allow_pickle=False) as arrays:
            shapes = dict(rgb=(n, *IMAGE_SIZE, 3), depth_m=(n, *IMAGE_SIZE), proprio=(n, 18),
                          previous=(n, 8), action=(n, 8), oracle=(n, STATE_SIZE), phase=(n,))
            if (not n or arrays["rgb"].dtype != np.uint8 or not np.all(arrays["depth_m"] > 0)
                    or not np.array_equal(arrays["tick"], np.arange(n) * STRIDE)):
                raise ValueError(f"Invalid synced image observations in {path.name}")
            for key, shape in shapes.items():
                if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                    raise ValueError(f"Invalid {key} in {path.name}")
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    collect(args.output, smoke=args.smoke)
