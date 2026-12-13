"""Plot the logged LeRobot optimization objective for each completed ACT run."""

import argparse
import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = re.compile(r"\bstep:\s*([\d.]+)([Kk]?)\b.*?\bloss:\s*([\d.eE+-]+)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "optimizer_step", "loss"))
        for path in sorted(args.log_dir.glob("act-*.log")):
            points = [(round(float(step) * (1000 if kilo else 1)), float(loss))
                      for step, kilo, loss in METRICS.findall(path.read_text(encoding="utf-8"))]
            if not points:
                raise ValueError(f"No LeRobot optimization metrics in {path}")
            writer.writerows((path.stem, step, loss) for step, loss in points)
            ax.plot(*zip(*points), label=path.stem)
    ax.set(xlabel="Optimizer step", ylabel="Training objective (L1 + KL)", title="RoboForge LeRobot ACT")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.figure, dpi=180)
