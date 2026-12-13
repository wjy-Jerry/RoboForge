"""Retrain the legacy privileged baseline on the ACT/waypoint demo IDs."""

import argparse
from pathlib import Path

import torch

from roboforge.vision_train import Archive, CORE_SEEDS, fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    archive = Archive(args.dataset, "cpu")
    for seed in CORE_SEEDS:
        fit(archive, args.output / f"state-matched-{seed}", "state", seed, 26, "all", None)
