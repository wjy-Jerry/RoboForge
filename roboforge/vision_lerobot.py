"""Optional local LeRobot Dataset v3 exporter with byte/value round-trip checks."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .data import write_json
from .vision_data import manifest_at
from .vision_scene import IMAGE_SIZE


def _vector(size: int, dtype="float32"):
    return dict(dtype=dtype, shape=(size,), names=None)


def export(dataset: Path, destination: Path, split: str, limit: int | None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    manifest = manifest_at(dataset)
    episodes = [row for row in manifest["episodes"] if row["split"] == split][:limit]
    if not episodes:
        raise ValueError("No episodes selected")
    repo_id = f"roboforge/vision-{split}"
    height, width = IMAGE_SIZE
    features = {
        "observation.images.learning": dict(dtype="image", shape=(height, width, 3),
                                             names=["height", "width", "channels"]),
        "observation.depth_m": dict(dtype="float32", shape=IMAGE_SIZE, names=["height", "width"]),
        "observation.state": _vector(18),
        "observation.previous_command": _vector(8),
        "action": _vector(8),
        "source_time_s": _vector(1),
        "simulation_seed": _vector(1, "int64"),
        "episode_success": _vector(1, "int64"),
    }
    # LeRobot's public create signature uses integer FPS. Keep source time explicitly.
    fps = round(1 / (manifest["stride"] * manifest["tick_s"]))
    writer = LeRobotDataset.create(repo_id, fps=fps, root=destination, features=features, use_videos=False)
    for episode in episodes:
        with np.load(dataset / episode["file"], allow_pickle=False) as arrays:
            for frame, tick in enumerate(arrays["tick"]):
                writer.add_frame({
                    "observation.images.learning": arrays["rgb"][frame],
                    "observation.depth_m": arrays["depth_m"][frame],
                    "observation.state": arrays["proprio"][frame],
                    "observation.previous_command": arrays["previous"][frame],
                    "action": arrays["action"][frame],
                    "source_time_s": np.array([tick * manifest["tick_s"]], dtype=np.float32),
                    "simulation_seed": np.array([episode["seed"]], dtype=np.int64),
                    "episode_success": np.array([episode["success"]], dtype=np.int64),
                    "task": episode["instruction"],
                })
            writer.save_episode()
    writer.finalize()
    reader = LeRobotDataset(repo_id, root=destination, download_videos=False)
    checks = 0
    offset = 0
    for episode in episodes:
        with np.load(dataset / episode["file"], allow_pickle=False) as arrays:
            for frame in (0, episode["frames"] - 1):
                row = reader[offset + frame]
                rgb = np.rint(row["observation.images.learning"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                np.testing.assert_array_equal(rgb, arrays["rgb"][frame])
                for feature, name in (("observation.depth_m", "depth_m"), ("action", "action"),
                                      ("observation.state", "proprio"), ("observation.previous_command", "previous")):
                    np.testing.assert_array_equal(np.asarray(row[feature]), arrays[name][frame])
                assert int(row["simulation_seed"].item()) == episode["seed"]
                assert int(row["episode_success"].item()) == int(episode["success"])
                assert row["task"] == episode["instruction"]
                np.testing.assert_allclose(row["source_time_s"].item(), arrays["tick"][frame] * manifest["tick_s"],
                                           atol=1e-6)
                checks += 1
        offset += episode["frames"]
    assert len(reader) == offset
    summary = dict(lerobot_version=version("lerobot"), format=reader.meta.info["codebase_version"],
                   episodes=len(episodes), split=split, dataset_frames=len(reader), roundtrip_frames=checks,
                   nominal_fps=fps, source_dt_s=manifest["stride"] * manifest["tick_s"],
                   image_encoding="Parquet image feature", camera_depth="float32 metres", seeds=[e["seed"] for e in episodes])
    write_json(destination / "roboforge-export.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    export(args.dataset, args.output, args.split, args.limit)
