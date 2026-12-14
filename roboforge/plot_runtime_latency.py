"""Render a standalone performance figure from the measured A/B files."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(directory: Path):
    def read(run, file):
        return json.loads((directory / run / file).read_text(encoding="utf-8"))

    names = ("holdout-inline", "holdout-worker")
    results = [read(name, "summary.json") for name in names]
    traces = [read(name, "trace-summary.json") for name in names]
    cases = results[0]["cases"]
    colors = ("#67768a", "#007d75")
    labels = ("Inline camera", "Worker camera")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    fig.patch.set_facecolor("#f7f9fc")
    for ax in axes:
        ax.set_facecolor("#f7f9fc")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)

    ax = axes[0]
    keys = ("p50_ms", "p95_ms", "p99_ms")
    for i, (row, color, label) in enumerate(zip(results, colors, labels)):
        values = [row["absolute_jitter"][key] for key in keys]
        bars = ax.bar(np.arange(3) + (i-.5)*.34, values, .34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], fontsize=9, padding=2)
    ax.set_yscale("log")
    ax.set_ylim(bottom=.02, top=100)
    ax.axhline(10, color="#a7522b", linestyle="--", linewidth=1, label="P95 target")
    ax.set_xticks(range(3), ("P50", "P95", "P99"))
    ax.set_ylabel("Absolute jitter (ms, log scale)")
    ax.set_title("Applied control periods")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax = axes[1]
    values = [100*row["deadline_miss_rate"] for row in traces]
    bars = ax.bar(range(2), values, width=.58, color=colors)
    ax.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=4)
    ax.set_xticks(range(2), ("Inline", "Worker"))
    ax.set_ylim(0, max(values)*1.28 if max(values) else 1)
    ax.set_ylabel("Scheduled slots missed (%)")
    ax.set_title("24 ms deadlines")

    ax = axes[2]
    for i, (result, trace, color) in enumerate(zip(results, traces, colors)):
        counts = (result["successes"], trace["nominal_watchdogs"])
        bars = ax.bar(np.arange(2) + (i-.5)*.34, counts, .34, color=color)
        ax.bar_label(bars, padding=3)
    ax.set_xticks(range(2), ("Placed", "Watchdog"))
    ax.set_ylim(0, cases)
    ax.set_ylabel(f"Cases (out of {cases})")
    ax.set_title("Holdout outcomes")

    fig.suptitle("RoboForge ROS 2 control latency", fontsize=18, fontweight="bold", x=.055, ha="left")
    fig.text(.055, .885, f"WSL2 · Fast DDS · MCAP enabled · Same {cases} tasks per configuration",
             color="#424d61")
    fig.tight_layout(rect=(.037, .04, .985, .84))
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"control-latency.{suffix}", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
