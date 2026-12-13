"""Score first ACT commands on every independently held-out validation frame."""

import argparse
from pathlib import Path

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
    actor = ACTActor(args.checkpoint, "cuda")
    dataset = LeRobotDataset("roboforge/act-validation", root=args.validation_dataset, download_videos=False)
    errors, gripper = [], []
    for index in range(len(dataset)):
        row = dataset[index]
        image = np.rint(row["observation.images.learning"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        state = row["observation.state"].numpy()
        predicted = actor.predict_action_chunk(image, state[:18], state[18:26], TASKS.index(row["task"]))[0]
        target = row["action"].numpy()
        errors.append(np.abs(predicted[:7] - target[:7]))
        gripper.append((predicted[7] >= 127.5) == (target[7] >= 127.5))
    write_json(args.output, dict(frames=len(errors), episodes=dataset.num_episodes,
                                arm_mae_rad_by_joint=np.mean(errors, axis=0).tolist(),
                                arm_mae_rad=float(np.mean(errors)), gripper_binary_accuracy=float(np.mean(gripper))))
