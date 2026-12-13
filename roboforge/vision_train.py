"""Train paired state and image behavior-cloning baselines."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import file_hash, write_json
from .learning import MLP
from .vision_data import manifest_at

MODES = ("state", "rgb", "rgbd", "chunk")
CORE_SEEDS = (7, 17, 27)
CHUNK = 4


class VisionBC(nn.Module):
    def __init__(self, channels: int, horizon: int):
        super().__init__()
        layers = []
        for width in (16, 24, 32, 32):
            layers.extend((nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.GroupNorm(4, width), nn.SiLU()))
            channels = width
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.fusion = nn.Sequential(nn.Linear(32 * 4 * 5 + 28, 192), nn.LayerNorm(192), nn.SiLU(),
                                    nn.Linear(192, 128), nn.SiLU())
        self.action = nn.Linear(128, horizon * 8)
        self.auxiliary = nn.Linear(128, 8)

    def forward(self, images, robot):
        hidden = self.fusion(torch.cat((self.encoder(images), robot), dim=-1))
        return self.action(hidden).reshape(len(robot), -1, 8), self.auxiliary(hidden)


def inputs(rgb, depth, mode: str):
    image = rgb.movedim(-1, 1).float().div(255)
    if mode != "rgb":
        image = torch.cat((image, ((depth.float().clamp(0.38, 1.2) - 0.75) / 0.35).unsqueeze(1)), dim=1)
    return image


def robot_inputs(proprio, previous, task):
    return torch.cat((proprio, previous[:, :7], previous[:, 7:] / 255, F.one_hot(task, 2).float()), dim=1)


class Archive:
    def __init__(self, root: Path, device: str):
        self.root = root
        self.device = device
        self.manifest = manifest_at(root)
        data = {key: [] for key in ("rgb", "depth_m", "proprio", "previous", "action", "oracle", "phase")}
        task = []
        stop = []
        self.slices = {}
        offset = 0
        for entry in self.manifest["episodes"]:
            if entry["split"] == "test" or not entry["success"]:
                continue
            with np.load(root / entry["file"], allow_pickle=False) as episode:
                for key in data:
                    data[key].append(episode[key])
            new_offset = offset + entry["frames"]
            task.extend([entry["task"]] * entry["frames"])
            stop.extend([new_offset] * entry["frames"])
            self.slices[entry["seed"]] = range(offset, new_offset)
            offset = new_offset
        self.data = {key: torch.as_tensor(np.concatenate(value), device=device) for key, value in data.items()}
        self.data["task"] = torch.tensor(task, device=device)
        self.data["stop"] = torch.tensor(stop, device=device)

    def selection(self, split: str, group: str, limit: int | None):
        entries = [entry for entry in self.manifest["episodes"] if entry["success"] and entry["split"] == split]
        if split == "train":
            if group not in ("fixed", "random", "all"):
                raise ValueError(f"Invalid training group {group}")
            if group != "all":
                entries = [entry for entry in entries if (entry["profile"] == "train-fixed") == (group == "fixed")]
            if group == "random":
                # Alternate independently sourced box and cylinder episodes before truncating.
                profile_bases = {"train-random-box": 31000, "train-random-cylinder": 32000,
                                 "train-random-rectangle": 32500}
                entries.sort(key=lambda entry: (entry["seed"] - profile_bases[entry["profile"]], entry["profile"]))
            entries = entries[:limit]
        seeds = [entry["seed"] for entry in entries]
        if not seeds:
            raise ValueError(f"Empty successful episode set for {split}")
        return torch.tensor([i for seed in seeds for i in self.slices[seed]], device=self.device), seeds


def build(mode: str):
    if mode == "state":
        return MLP()
    return VisionBC(3 if mode == "rgb" else 4, CHUNK if mode == "chunk" else 1)


def batch_loss(model, data, rows, mode, norms):
    horizon = CHUNK if mode == "chunk" else 1
    steps = rows[:, None] + torch.arange(horizon, device=rows.device)
    stop = data["stop"][rows, None]
    valid = steps < stop
    actions = data["action"][torch.minimum(steps, stop - 1)]
    arms = (actions[..., :7] - norms["action_mean"]) / norms["action_std"]
    if mode == "state":
        features = data["oracle"][rows]
        predict = model((features - norms["mean"]) / norms["std"])[:, None]
        aux = 0
    else:
        features = robot_inputs(data["proprio"][rows], data["previous"][rows], data["task"][rows])
        image = inputs(data["rgb"][rows], data["depth_m"][rows] if mode != "rgb" else None, mode)
        predict, phase = model(image, (features - norms["mean"]) / norms["std"])
        aux = 0.06 * F.cross_entropy(phase.float(), data["phase"][rows])
    joint = (predict[..., :7].float() - arms).square().mean(dim=-1)
    gripper = F.binary_cross_entropy_with_logits(predict[..., 7].float(), actions[..., 7] / 255, reduction="none")
    imitation = ((joint + gripper) * valid).sum() / valid.sum()
    return imitation + aux, imitation.detach()


def fit(archive: Archive, output: Path, mode: str, seed: int, epochs: int, group: str, limit: int):
    started = perf_counter()
    data = archive.data
    train, train_seeds = archive.selection("train", group, limit)
    val, val_seeds = archive.selection("validation", group, None)
    device = archive.device
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if mode == "state":
        features = data["oracle"][train]
    else:
        features = robot_inputs(data["proprio"][train], data["previous"][train], data["task"][train])
    targets = data["action"][train, :7]
    norms = dict(mean=features.mean(0), std=features.std(0).clamp_min(0.035),
                 action_mean=targets.mean(0), action_std=targets.std(0).clamp_min(0.03))
    model = build(mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    output.mkdir(parents=True, exist_ok=False)
    batch_size = 96
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for rows in train[torch.randperm(len(train), device=device)].split(batch_size):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda", dtype=torch.float16):
                loss, imitation = batch_loss(model, data, rows, mode, norms)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(opt)
            scaler.update()
            total += imitation * len(rows)
        model.eval()
        with torch.no_grad():
            validation = sum(batch_loss(model, data, rows, mode, norms)[1] * len(rows)
                             for rows in val.split(batch_size)) / len(val)
        loss_value = float(validation)
        history.append(dict(epoch=epoch, train=float(total / len(train)), validation=loss_value))
        if loss_value < best:
            best, best_epoch = loss_value, epoch
            torch.save(dict(mode=mode, parameters=model.state_dict(), norms=norms), output / "best.pt")
    checkpoint = output / "best.pt"
    report = dict(mode=mode, seed=seed, train_group=group, train_seeds=train_seeds,
                  validation_seeds=val_seeds, device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda, epochs=epochs,
                  parameters=sum(p.numel() for p in model.parameters()), best_epoch=best_epoch, best_validation=best,
                  training_wall_s=perf_counter() - started, history=history, checkpoint_sha256=file_hash(checkpoint),
                  dataset_manifest_sha256=file_hash(archive.root / "manifest.json"),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None)
    write_json(output / "training.json", report)
    print(f"{output.name}: val={best:.5f}, {report['training_wall_s']:.1f}s", flush=True)
    return report


class Actor:
    """Pure inference boundary. Input objects have no simulator methods or episode phase."""

    def __init__(self, checkpoint: Path, device: str = "cpu"):
        checkpoint = torch.load(checkpoint, map_location=device, weights_only=True)
        self.mode = checkpoint["mode"]
        self.norms = checkpoint["norms"]
        self.model = build(self.mode).to(device).eval()
        self.model.load_state_dict(checkpoint["parameters"])
        self.device = device

    def _decode(self, output):
        joints = output[..., :7] * self.norms["action_std"] + self.norms["action_mean"]
        return torch.cat((joints, (output[..., 7:] > 0) * 255), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def state(self, oracle):
        x = torch.as_tensor(oracle, dtype=torch.float32, device=self.device)
        return self._decode(self.model((x - self.norms["mean"]) / self.norms["std"]))

    @torch.inference_mode()
    def vision(self, rgb, depth, proprio, previous, task):
        tensor = lambda value: torch.as_tensor(value, device=self.device).unsqueeze(0)
        x = robot_inputs(tensor(proprio), tensor(previous), tensor(task))
        image = inputs(tensor(rgb), tensor(depth) if depth is not None else None, self.mode)
        values, _ = self.model(image, (x - self.norms["mean"]) / self.norms["std"])
        return self._decode(values[0])


def matrix(dataset: Path, destination: Path, device: str, epochs: int):
    torch.set_num_threads(2)
    archive = Archive(dataset, device)
    for mode in MODES:
        for seed in CORE_SEEDS:
            fit(archive, destination / f"{mode}-{seed}", mode, seed, epochs, "random", 60)
    fit(archive, destination / "rgbd-small", "rgbd", 7, epochs, "random", 18)
    fit(archive, destination / "rgbd-fixed", "rgbd", 7, epochs, "fixed", 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    matrix(args.dataset, args.output, args.device, args.epochs)
