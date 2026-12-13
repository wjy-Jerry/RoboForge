"""Run the official LeRobot LIBERO evaluation and record process-local CUDA peaks."""

import json
import sys
from pathlib import Path

import torch
from lerobot.scripts.lerobot_eval import main


if __name__ == "__main__":
    output = Path(next(arg.split("=", 1)[1] for arg in sys.argv[1:] if arg.startswith("--output_dir=")))
    torch.cuda.reset_peak_memory_stats()
    try:
        main()
    finally:
        output.with_suffix(".resources.json").write_text(json.dumps({
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }, indent=2) + "\n", encoding="utf-8")
