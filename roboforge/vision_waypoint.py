"""Calibrated RGB-D waypoints learned from demonstrated joint-command sequences."""

import argparse
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch
from torch import nn

from .data import file_hash, write_json
from .runtime import PHASES
from .vision_data import manifest_at
from .vision_scene import IMAGE_SIZE


def estimate_source(rgb, depth, camera_position, camera_quaternion, task):
    """Use only camera pixels, calibration and instruction lane to estimate a visible tabletop item."""
    height, width = IMAGE_SIZE
    row, col = np.indices(IMAGE_SIZE)
    focal = height / (2 * np.tan(np.deg2rad(43) / 2))
    camera_coordinates = np.stack(((col + 0.5 - width / 2) * depth / focal,
                                   (height / 2 - row - 0.5) * depth / focal, -depth), axis=-1)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(camera_quaternion, dtype=np.float64))
    xyz = camera_coordinates @ rotation.reshape(3, 3).T + camera_position
    x, y, z = np.moveaxis(xyz, -1, 0)
    lane = y if task == 0 else -y
    chroma = rgb.max(axis=-1).astype(float) - rgb.min(axis=-1)
    mask = (x > 0.30) & (x < 0.53) & (lane > .065) & (lane < .26) & (abs(z - .038) < .006) & (chroma > 25)
    points = xyz[mask]
    if len(points) < 3:
        raise ValueError("No visible tabletop object for the requested lane")
    return np.median(points[:, :2], axis=0).astype(np.float32)


def features(rgb, depth, proprio, task, config):
    xy = estimate_source(rgb, depth, config["camera_position"], config["camera_quaternion"], task)
    return np.array([(xy[0] - .42) / .05, (abs(xy[1]) - .15) / .05, 1 - 2 * task,
                     proprio[0] / .25, (proprio[3] + 2.1) / .25], dtype=np.float32)


def _network():
    return nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 8 * len(PHASES)))


def _arrays(root, rows, device):
    x, y, rejected = [], [], []
    for row in rows:
        with np.load(root / row["file"], allow_pickle=False) as data:
            try:
                observation = features(data["rgb"][0], data["depth_m"][0], data["proprio"][0], row["task"],
                                       row["config"])
            except ValueError:
                rejected.append(row["seed"])
                continue
            commands = np.stack([data["action"][np.flatnonzero(data["phase"] == phase)[0]]
                                 for phase in range(len(PHASES))])
            x.append(observation)
            y.append(commands)
    return (torch.as_tensor(np.asarray(x), device=device), torch.as_tensor(np.asarray(y), device=device), rejected)


def fit(dataset: Path, destination: Path, device: str, seed: int):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    rows = [entry for entry in manifest_at(dataset)["episodes"] if entry["success"]]
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    x, y, rejected = _arrays(dataset, training, device)
    val_x, val_y, val_rejected = _arrays(dataset, validation, device)
    if len(x) < 10 or not len(val_x):
        raise ValueError("Insufficient visible demonstrations")
    arm_mean = y[..., :7].mean(0)
    arm_std = y[..., :7].std(0).clamp_min(.03)
    model = _network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)

    def loss(inputs, actions):
        result = model(inputs).reshape(len(inputs), len(PHASES), 8)
        arm = (actions[..., :7] - arm_mean) / arm_std
        return nn.functional.mse_loss(result[..., :7], arm) + nn.functional.binary_cross_entropy_with_logits(
            result[..., 7], actions[..., 7] / 255)

    destination.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    history = []
    for epoch in range(1, 481):
        optimizer.zero_grad(set_to_none=True)
        current = loss(x, y)
        current.backward()
        optimizer.step()
        with torch.no_grad():
            value = float(loss(val_x, val_y))
        history.append(dict(epoch=epoch, train=float(current.detach()), validation=value))
        if value < best:
            best, best_epoch = value, epoch
            torch.save(dict(parameters=model.state_dict(), mean=arm_mean, std=arm_std), destination / "best.pt")
    write_json(destination / "training.json", dict(mode="waypoint", seed=seed, best_epoch=best_epoch,
               best_validation=best, history=history, train_seeds=[row["seed"] for row in training if row["seed"] not in rejected],
               validation_seeds=[row["seed"] for row in validation if row["seed"] not in val_rejected],
               train_localization_rejected_seeds=rejected, validation_localization_rejected_seeds=val_rejected,
               parameters=sum(p.numel() for p in model.parameters()), device=device,
               torch_version=str(torch.__version__), training_wall_s=perf_counter() - started,
               peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
               peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
               checkpoint_sha256=file_hash(destination / "best.pt"),
               dataset_manifest_sha256=file_hash(dataset / "manifest.json")))
    print(f"waypoint-{seed}: val={best:.5f}, {len(x)} train / {len(val_x)} validation demonstrations", flush=True)


class WaypointActor:
    mode = "waypoint"

    def __init__(self, checkpoint: Path, device: str = "cpu"):
        data = torch.load(checkpoint, map_location=device, weights_only=True)
        self.model = _network().to(device).eval()
        self.model.load_state_dict(data["parameters"])
        self.mean, self.std = data["mean"], data["std"]
        self.device = device

    @torch.inference_mode()
    def propose(self, rgb, depth, proprio, task, calibration):
        vector = features(rgb, depth, proprio, task, calibration)
        result = self.model(torch.as_tensor(vector, device=self.device)).reshape(len(PHASES), 8)
        return torch.cat((result[:, :7] * self.std + self.mean, (result[:, 7:] > 0) * 255), dim=1).cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    fit(args.dataset, args.output, args.device, args.seed)
