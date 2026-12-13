"""Measure synchronous ACT runtime latency from real validation observations."""

import argparse
from pathlib import Path
from time import perf_counter_ns

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import torch

from roboforge.data import write_json
from roboforge.vision_act import ACTActor
from roboforge.vision_scene import TASKS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("validation_dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    actor = ACTActor(args.checkpoint, "cuda")
    dataset = LeRobotDataset("roboforge/act-validation", root=args.validation_dataset, episodes=[0], download_videos=False)
    observations = []
    for index in range(len(dataset)):
        row = dataset[index]
        image = np.rint(row["observation.images.learning"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        state = row["observation.state"].numpy()
        observations.append((image, state[:18], state[18:26], TASKS.index(row["task"])))
    for observation in observations[:10]:
        actor.predict_action_chunk(*observation)
    elapsed_ms = []
    for observation in observations * 3:
        start = perf_counter_ns()
        actor.predict_action_chunk(*observation)
        elapsed_ms.append((perf_counter_ns() - start) / 1e6)
    write_json(args.output, dict(
        device=torch.cuda.get_device_name(), source="first validation episode", warmup_calls=10,
        samples=len(elapsed_ms), latency_ms=elapsed_ms,
        p50_ms=float(np.percentile(elapsed_ms, 50)), p95_ms=float(np.percentile(elapsed_ms, 95)),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    ))
