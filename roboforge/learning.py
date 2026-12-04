"""Train and load a stage-conditioned behavior cloning policy."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .data import validate, write_json
from .runtime import STATE_SIZE


class MLP(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(STATE_SIZE, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8))


def tensors(root: Path, entries: list, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not entries:
        raise ValueError("No usable expert episodes in requested split")
    states, actions = [], []
    for entry in entries:
        with np.load(root / entry["file"], allow_pickle=False) as data:
            states.append(data["state"])
            actions.append(data["action"])
    return tuple(torch.as_tensor(np.concatenate(rows), device=device) for rows in (states, actions))


def loss_of(prediction, expected):
    return nn.functional.mse_loss(prediction[:, :7], expected[:, :7]) + nn.functional.binary_cross_entropy_with_logits(
        prediction[:, 7], expected[:, 7])


def train(root: Path, out: Path, *, epochs: int, limit: int | None = None, seed: int = 7,
          device: str = "cpu") -> dict:
    if epochs <= 0 or (limit is not None and limit <= 0):
        raise ValueError("Epochs and episode limit must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    manifest = validate(root)
    groups = {split: [entry for entry in manifest["episodes"] if entry["split"] == split and entry["success"]]
              for split in ("train", "validation", "test")}
    groups["train"] = groups["train"][:limit]
    train_x, train_y = tensors(root, groups["train"], device)
    val_x, val_y = tensors(root, groups["validation"], device)
    mean_x, std_x = train_x.mean(0), train_x.std(0).clamp_min(0.01)
    mean_y, std_y = train_y[:, :7].mean(0), train_y[:, :7].std(0).clamp_min(0.02)

    def normalized_actions(actions):
        return torch.cat(((actions[:, :7] - mean_y) / std_y, actions[:, 7:] / 255), dim=1)

    train_x, val_x = (train_x - mean_x) / std_x, (val_x - mean_x) / std_x
    train_y, val_y = normalized_actions(train_y), normalized_actions(val_y)
    model = MLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = torch.zeros((), device=device)
        model.train()
        for rows in torch.randperm(len(train_x), device=device).split(256):
            optimizer.zero_grad()
            loss = loss_of(model(train_x[rows]), train_y[rows])
            loss.backward()
            optimizer.step()
            train_loss += loss.detach() * len(rows)
        model.eval()
        with torch.no_grad():
            val = float(loss_of(model(val_x), val_y))
        history.append(dict(epoch=epoch, train=float(train_loss / len(train_x)), validation=val))
        if val < best:
            best, best_epoch = val, epoch
            torch.save(dict(model=model.state_dict(), mean_x=mean_x, std_x=std_x, mean_y=mean_y, std_y=std_y),
                       out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"])
    test_x, test_y = tensors(root, groups["test"], device)
    with torch.no_grad():
        test_loss = float(loss_of(model((test_x - mean_x) / std_x), normalized_actions(test_y)))
    report = dict(seed=seed, device=device, torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                  peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
                  peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
                  wall_s=perf_counter() - started, history=history, best_epoch=best_epoch, best_validation=best,
                  held_out_frame_loss=test_loss, seeds={split: [entry["seed"] for entry in entries]
                                                       for split, entries in groups.items()})
    write_json(out / "training.json", report)
    return report


def load_policy(checkpoint: Path, device: str = "cpu"):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = MLP().to(device)
    model.load_state_dict(state["model"])
    model.eval()

    @torch.inference_mode()
    def act(observation):
        x = torch.as_tensor(observation, device=device)
        answer = model((x - state["mean_x"]) / state["std_x"])
        joint = answer[:7] * state["std_y"] + state["mean_y"]
        return torch.cat((joint, (answer[7:] > 0) * 255)).cpu().numpy()

    return act


def plot(training_logs: list[Path], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for path in training_logs:
        log = json.loads(path.read_text(encoding="utf-8"))
        label = f"{len(log['seeds']['train'])} training episodes"
        for field, linestyle in (("train", "--"), ("validation", "-")):
            axes.semilogy([row["epoch"] for row in log["history"]], [row[field] for row in log["history"]],
                         label=f"{label}, {field}", linestyle=linestyle)
    axes.set(xlabel="Epoch", ylabel="Normalized arm MSE + gripper BCE",
             title="Franka Panda behavior cloning")
    axes.grid(alpha=0.2)
    axes.legend()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
