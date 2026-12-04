"""Paired, held-out scenario evaluation and durable per-episode evidence."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco
import numpy as np

from .data import write_json
from .runtime import Plan, Sort, episode, rule_plan
from .sim import PandaSim


@dataclass(frozen=True)
class Case:
    seed: int
    domain: str
    perturbation: str
    instruction: str
    expected: tuple[str, ...]


def scenarios(trials: int):
    prompts = (
        ("sort red then blue", ("red", "blue")),
        ("sort blue then red", ("blue", "red")),
        ("sort red", ("red",)),
        ("sort blue", ("blue",)),
    )
    for group, (domain, perturbation) in enumerate((
        ("nominal", "none"), ("wide", "none"), ("wide", "relocate"),
        ("nominal", "grasp-slip"), ("nominal", "occlusion"),
    )):
        for index in range(trials):
            instruction, expected = prompts[index % len(prompts)]
            yield Case(9100 + group * 100 + index, domain, perturbation, instruction, expected)


def summarize(rows: list[dict]) -> dict:
    attempts = [attempt for row in rows for attempt in row["attempts"]]
    retries = [attempt for attempt in attempts if attempt["attempt"] == 2]
    inference = [sample for row in rows for sample in row["inference_ns"]]
    ticks = sum(row["ticks"] for row in rows)
    wide = [row for row in rows if row["domain"] == "wide" and row["perturbation"] == "none"]
    successes = sum(row["success"] for row in rows)
    return {
        "episodes": len(rows), "successes": successes, "task_success_rate": successes / len(rows),
        "planning_success_rate": sum(row["planning_success"] for row in rows) / len(rows),
        "skill_execution_success_rate": sum(a["success"] for a in attempts) / len(attempts) if attempts else None,
        "recovery_attempts": len(retries),
        "recovery_rate": sum(a["success"] for a in retries) / len(retries) if retries else None,
        "mean_episode_ticks": ticks / len(rows),
        "collision_episode_rate": sum(bool(row["collision_ticks"]) for row in rows) / len(rows),
        "collision_tick_rate": sum(row["collision_ticks"] for row in rows) / ticks if ticks else None,
        "policy_latency_ms_p50": float(np.percentile(inference, 50) / 1e6) if inference else None,
        "policy_latency_ms_p95": float(np.percentile(inference, 95) / 1e6) if inference else None,
        "mean_physics_steps_per_s": float(np.mean([row["physics_steps_per_s"] for row in rows])),
        "generalization_success_rate": sum(row["success"] for row in wide) / len(wide) if wide else None,
        "failures": dict(Counter(row["failure"] for row in rows if row["failure"])),
    }


def evaluate(output: Path, *, trials: int, local_planner=None, policies: dict | None = None,
             model_id: str | None = None) -> dict:
    if not 1 <= trials <= 100:
        raise ValueError("Use 1–100 trials per scenario to preserve disjoint seeds")
    output.mkdir(parents=True, exist_ok=False)
    variants = {
        "rule-state-open": ("rule", "state", False, None),
        "rule-state-recovery": ("rule", "state", True, None),
        "rule-rgbd-recovery": ("rule", "rgbd", True, None),
    }
    if local_planner is not None:
        variants.update({
            "llm-state-open": ("local-llm", "state", False, None),
            "llm-state-recovery": ("local-llm", "state", True, None),
        })
    for name, policy in (policies or {}).items():
        variants[name] = ("rule", "state", False, policy)
    cases = list(scenarios(trials))
    write_json(output / "protocol.json", dict(mujoco=mujoco.__version__, python=platform.python_version(),
                system=platform.platform(), machine=platform.machine(), model_id=model_id,
                scenarios=[asdict(case) for case in cases], variants=list(variants)))
    groups = {name: [] for name in variants}
    learned_plans = {}
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as stream, PandaSim() as sim:
        for case in cases:
            for name, (planner, perception, recovery, policy) in variants.items():
                if planner == "local-llm" and case.instruction not in learned_plans:
                    began = perf_counter()
                    error, scores, plan = None, None, None
                    try:
                        plan, scores = local_planner.score(case.instruction)
                    except ValueError as exc:
                        error = str(exc)
                    learned_plans[case.instruction] = (plan, scores, error, perf_counter() - began)
                if planner == "local-llm":
                    plan, scores, error, planning_s = learned_plans[case.instruction]
                else:
                    began = perf_counter()
                    plan, scores, error = rule_plan(case.instruction), None, None
                    planning_s = perf_counter() - began
                if plan is None:
                    row = dict(attempts=[], inference_ns=[], ticks=0, collision_ticks=0, plan=[],
                               success=False, physics_steps_per_s=0.0, events=[], wall_s=0.0)
                else:
                    row = episode(sim, plan, case.seed, domain=case.domain, perturbation=case.perturbation,
                                  recovery=recovery, percept=perception, planner=planner, policy=policy)
                correct = plan == Plan(tuple(Sort(color) for color in case.expected))
                physical_success = row["success"]
                failure = None
                if not correct:
                    failure = "plan_rejected" if plan is None else "plan_mismatch"
                elif not physical_success:
                    failure = row["attempts"][-1]["reason"]
                row.update(asdict(case), variant=name, planning_success=correct, planner=planner,
                           planner_probabilities=scores, planner_error=error, planning_s=planning_s,
                           physical_success=physical_success, success=correct and physical_success, failure=failure)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                groups[name].append(row)
    report = {name: dict(overall=summarize(rows), scenarios={
        f"{domain}/{fault}": summarize([row for row in rows if row["domain"] == domain and row["perturbation"] == fault])
        for domain, fault in dict.fromkeys((case.domain, case.perturbation) for case in cases)
    }) for name, rows in groups.items()}
    write_json(output / "summary.json", report)
    return report
