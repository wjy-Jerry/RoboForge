"""Small exploratory language-only probe, separate from the physics benchmark."""

import argparse
from pathlib import Path
from time import perf_counter

from .data import write_json
from .planner import LocalPlanner

PROMPTS = (
    ("Please put away both cubes, red first.", ("red", "blue")),
    ("Put the blue cube away before the red one.", ("blue", "red")),
    ("Please move only the red cube.", ("red",)),
    ("Do not touch the red cube. Put the blue block away.", ("blue",)),
    ("Move the green cube.", ()),
    ("Leave both cubes where they are.", ()),
    ("请先分拣蓝色，然后分拣红色。", ("blue", "red")),
    ("请只分拣蓝色方块。", ("blue",)),
)


def run(model: Path, name: str, device: str, output: Path) -> None:
    planner = LocalPlanner(model, device)
    rows = []
    for command, expected in PROMPTS:
        probabilities = None
        started = perf_counter()
        try:
            plan, probabilities = planner.score(command)
            predicted, error = tuple(step.color for step in plan.steps), None
        except ValueError as exc:
            predicted, error = (), str(exc)
        rows.append(dict(command=command, expected=expected, predicted=predicted, correct=predicted == expected,
                         probabilities=probabilities, error=error, wall_s=perf_counter() - started))
    write_json(output, dict(model=name, device=device, correct=sum(row["correct"] for row in rows), rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    options = parser.parse_args()
    run(options.model, options.name, options.device, options.output)
