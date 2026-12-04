"""Episode-level recording, validation and visual playback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .runtime import TRACE_PHASES, STATE_SIZE, episode, rule_plan
from .sim import COLORS, PandaSim, SUBSTEPS

SCHEMA = "roboforge/episode-v1"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


class Recorder:
    def __init__(self, image_stride: int = 0, capture_demo: bool = False):
        self.image_stride = image_stride
        self.capture_demo = capture_demo
        self.rows = []
        self.images = []
        self.frames = []

    def __call__(self, sim, features, action, color, phase):
        self.rows.append((sim.steps, features.copy(), action.copy(), sim.data.qpos.copy(),
                          COLORS.index(color), TRACE_PHASES.index(phase)))
        if self.image_stride and (len(self.rows) - 1) % self.image_stride == 0:
            rgb = sim.render()[::4, ::4].copy()
            depth = sim.render(depth=True)[::4, ::4].copy()
            self.images.append((len(self.rows) - 1, rgb, depth))
            if self.capture_demo:
                self.frames.append(annotated(sim.render("demo"), f"{color}  |  {phase}   ·   tick {sim.steps}"))

    def save(self, path: Path):
        tick, features, action, qpos, color, phase = [np.asarray(values) for values in zip(*self.rows)]
        arrays = dict(tick=tick, state=features, action=action.astype(np.float32), qpos=qpos,
                      color=color, phase=phase)
        if self.images:
            image_index, rgb, depth = [np.asarray(values) for values in zip(*self.images)]
            arrays.update(image_index=image_index, rgb=rgb, depth_m=depth)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)


def collect(root: Path, count: int, *, image_stride: int = 0, domain: str = "nominal",
            seed_base: int = 0, include_fault: bool = False) -> dict:
    if count < 16 or image_stride < 0 or seed_base < 0:
        raise ValueError("Collection requires at least 16 episodes and nonnegative stride/seed")
    root.mkdir(parents=True, exist_ok=False)
    episodes = []
    train_end, val_end = count * 7 // 10, count * 85 // 100
    with PandaSim() as sim:
        for index in range(count):
            seed = seed_base + index
            split = "train" if index < train_end else "validation" if index < val_end else "test"
            instruction = "sort both" if index % 2 == 0 else "sort blue then red"
            record = Recorder(image_stride)
            perturbation = "grasp-slip" if include_fault and index % 8 == 0 else "none"
            trace = episode(sim, rule_plan(instruction), seed, domain=domain, observer=record,
                            recovery=False, perturbation=perturbation)
            path = root / f"episode-{seed:06d}.npz"
            record.save(path)
            write_json(path.with_suffix(".json"), trace)
            episodes.append(dict(seed=seed, split=split, file=path.name, sha256=file_hash(path),
                                 success=trace["success"], frames=len(record.rows),
                                 failure=None if trace["success"] else trace["attempts"][-1]["reason"]))
    manifest = dict(schema=SCHEMA, domain=domain, image_stride=image_stride,
                    dt_s=SUBSTEPS * 0.002, episodes=episodes)
    write_json(root / "manifest.json", manifest)
    validate(root)
    return manifest


def validate(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported dataset schema")
    entries = manifest["episodes"]
    if len({entry["seed"] for entry in entries}) != len(entries):
        raise ValueError("Episode seeds are duplicated across the dataset")
    if {entry["split"] for entry in entries} != {"train", "validation", "test"}:
        raise ValueError("Dataset must have three episode-level splits")
    for entry in entries:
        path = root / entry["file"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            frame_count = entry["frames"]
            for key, width in (("state", STATE_SIZE), ("action", 8), ("qpos", 23)):
                if data[key].shape != (frame_count, width) or not np.isfinite(data[key]).all():
                    raise ValueError(f"Invalid {key} in {path.name}")
            if frame_count < 1 or not np.array_equal(data["tick"], np.arange(frame_count)):
                raise ValueError(f"Invalid ticks in {path.name}")
            if manifest["image_stride"]:
                expected = np.arange(0, frame_count, manifest["image_stride"])
                depth, rgb = data["depth_m"], data["rgb"]
                if (not np.array_equal(data["image_index"], expected)
                        or rgb.shape != (len(expected), 72, 96, 3) or rgb.dtype != np.uint8
                        or depth.shape != (len(expected), 72, 96) or not np.isfinite(depth).all()
                        or np.any(depth <= 0)):
                    raise ValueError(f"Invalid RGB-D in {path.name}")
    return manifest


def annotated(rgb, text: str) -> Image.Image:
    frame = Image.fromarray(rgb)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, frame.height - 27, frame.width, frame.height), fill="#101622")
    draw.text((10, frame.height - 21), text, fill="#edf3fc")
    return frame


def save_gif(frames: list[Image.Image], path: Path, stride: int) -> None:
    if not frames:
        raise ValueError("Cannot save a replay with zero frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=24 * stride)


def replay(trajectory: Path, path: Path, stride: int = 8) -> None:
    if stride < 1:
        raise ValueError("Replay stride must be positive")
    with np.load(trajectory, allow_pickle=False) as data, PandaSim() as sim:
        frames = []
        for index in range(0, len(data["tick"]), stride):
            sim.data.qpos[:] = data["qpos"][index]
            mj.mj_forward(sim.model, sim.data)
            color = COLORS[data["color"][index]]
            phase = TRACE_PHASES[data["phase"][index]]
            frames.append(annotated(sim.render("demo"), f"{color}  |  {phase}   ·   tick {index}"))
        save_gif(frames, path, stride)
