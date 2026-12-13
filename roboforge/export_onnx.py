"""Export the published waypoint actor, including its output decoding."""
import argparse
from pathlib import Path

import onnx
import torch

from .data import file_hash
from .vision_waypoint import WaypointActor

RELEASE_CHECKPOINT = "9ec02b6ada82567da3b70881d5bf742de974e2f2fb87f55122ffc318b1e2126d"


class ExportModel(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.model = actor.model
        self.register_buffer("mean", actor.mean)
        self.register_buffer("std", actor.std)

    def forward(self, features):
        raw = self.model(features).reshape(8, 8)
        return torch.cat((raw[:, :7] * self.std + self.mean,
                          (raw[:, 7:] > 0).to(raw.dtype) * 255), dim=1)


def export(checkpoint: Path, output: Path):
    if file_hash(checkpoint) != RELEASE_CHECKPOINT:
        raise ValueError("Expected the frozen waypoint-7 checkpoint")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = ExportModel(WaypointActor(checkpoint)).eval()
    with torch.inference_mode():
        torch.onnx.export(model, torch.zeros((1, 5)), output, opset_version=17,
                          input_names=["features"], output_names=["waypoints"], dynamo=False)
    onnx.checker.check_model(output)
    print(f"{file_hash(output)}  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
