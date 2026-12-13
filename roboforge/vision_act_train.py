"""Run the standard LeRobot training CLI and record process-local CUDA peaks."""

import json
import os
import sys
from pathlib import Path

import torch
from lerobot.scripts.lerobot_train import main


if __name__ == "__main__":
    target = Path(os.environ["ROBOFORGE_TRAIN_RESOURCES"])
    if not torch.cuda.is_available():
        sys.exit("This experiment requires the local CUDA device")
    torch.cuda.reset_peak_memory_stats()
    try:
        main()
    finally:
        target.write_text(json.dumps({
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }, indent=2) + "\n", encoding="utf-8")
