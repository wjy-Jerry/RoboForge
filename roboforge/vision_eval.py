"""Fixed held-out rollouts and explicit simulator truth boundaries."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import mujoco
import numpy as np

from .data import file_hash, write_json
from .runtime import DURATIONS, RobotSkills, Sort
from .sim import COLORS, HALF, HOME
from .vision_scene import PROFILES, STRIDE, TASKS, VisionScene


@dataclass(frozen=True)
class Trial:
    profile: str
    seed: int
    task: int
    fault: str


SUITE = (
    ("test-position", 51000, "none"), ("test-appearance", 52000, "none"),
    ("test-camera", 53000, "none"), ("test-dynamics", 54000, "none"),
    ("test-position", 55000, "relocate"), ("test-position", 56000, "grasp-slip"),
)
FAULT_TICKS = {"relocate": 28, "grasp-slip": 86}
HORIZON = 224


class EvaluationScene(VisionScene):
    """Applies scheduled scenario interventions independently of controller internals."""

    def prepare(self, trial: Trial):
        self.trial = trial
        self.interventions = []
        return self.configure(trial.profile, trial.seed, trial.task)

    def step(self, action, allowed_object=None):
        super().step(action, allowed_object)
        fault = self.trial.fault
        if self.steps == FAULT_TICKS.get(fault):
            color = COLORS[self.trial.task]
            before = self.object_xyz(color)
            offset = -1 if self.trial.task else 1
            delta_x = -0.035 if fault == "relocate" else 0
            after = [before[0] + delta_x, before[1] + offset * 0.045, HALF + 0.001]
            self.set_object(color, after)
            self.interventions.append(dict(kind=fault, tick=self.steps, before=before.tolist(), after=after))


def reset_arm(scene, color: str) -> bool:
    opening = [*scene.data.ctrl[:7], 255]
    for action, duration in ((opening, 12), ([*HOME, 255], 42)):
        for _ in range(duration):
            scene.step(action, color)
            if scene.last_collision:
                return False
    return True


def vision_rollout(scene: EvaluationScene, trial: Trial, actor, recovery: bool, capture=None):
    color = COLORS[trial.task]
    attempt_started = 0
    latencies = []
    retry_at = None
    empty_ticks = 0
    commands = []
    requires_depth = getattr(actor, "requires_depth", actor.mode != "rgb")
    execution_steps = getattr(actor, "execution_steps", 2 if actor.mode == "chunk" else 1)
    while scene.steps < attempt_started + HORIZON:
        rgb, depth, proprio = scene.sensors(depth=requires_depth or capture is not None)
        previous = scene.data.ctrl.astype(np.float32)
        began = perf_counter_ns()
        plan = actor.vision(rgb, depth if requires_depth else None, proprio, previous, trial.task)
        latencies.append(perf_counter_ns() - began)
        retry_now = False
        for index, command in enumerate(plan[:execution_steps]):
            commands.append(dict(tick=scene.steps, action=command.tolist(), queue_index=index))
            if capture is not None:
                if index == 0:
                    capture(scene, rgb, depth, proprio, command)
                else:
                    capture(scene, *scene.sensors(), command)
            for _ in range(STRIDE):
                scene.step(command, color)
                if scene.last_collision:
                    return "unexpected_contact", retry_at, latencies, commands
                closed_empty = command[7] == 0 and scene.data.qpos[7:9].sum() < 0.012
                empty_ticks = empty_ticks + 1 if closed_empty else 0
                if recovery and retry_at is None and empty_ticks >= 18:
                    retry_now = True
                    break
            if retry_now or scene.steps >= attempt_started + HORIZON:
                break
        if retry_now:
            retry_at = scene.steps
            if not reset_arm(scene, color):
                return "recovery_contact", retry_at, latencies, commands
            empty_ticks = 0
            attempt_started = scene.steps
    return "horizon", retry_at, latencies, commands


def waypoint_rollout(scene, trial, actor, calibration, capture):
    color = COLORS[trial.task]
    rgb, depth, proprio = scene.sensors()
    began = perf_counter_ns()
    try:
        actions = actor.propose(rgb, depth, proprio, trial.task, calibration)
    except ValueError:
        return "initial_perception_failed", [perf_counter_ns() - began], []
    timing = [perf_counter_ns() - began]
    trace = []
    for stage, (duration, command) in enumerate(zip(DURATIONS, actions)):
        trace.append(dict(tick=scene.steps, action=command.tolist(), external_stage=stage))
        for tick in range(duration):
            if capture is not None and tick % STRIDE == 0:
                capture(scene, *scene.sensors(), command)
            scene.step(command, color)
            if scene.last_collision:
                return "unexpected_contact", timing, trace
    return "horizon", timing, trace


def rollout(scene: EvaluationScene, trial: Trial, actor=None, recovery: bool = False, capture=None) -> dict:
    config = scene.prepare(trial)
    color = COLORS[trial.task]
    attempts = []
    began = perf_counter_ns()
    if actor is None or actor.mode == "state":
        skills = RobotSkills(scene, policy=actor.state if actor is not None else None)
        result = skills.execute(Sort(color), scene.object_xyz(color))
        attempts.append(asdict(result))
        reason, retry, commands = result.reason, None, []
        latencies = skills.inference_ns
    elif actor.mode == "waypoint":
        calibration = {key: config[key] for key in ("camera_position", "camera_quaternion")}
        reason, latencies, commands = waypoint_rollout(scene, trial, actor, calibration, capture)
        retry = None
    else:
        reason, retry, latencies, commands = vision_rollout(scene, trial, actor, recovery, capture)
    elapsed = perf_counter_ns() - began
    # Simulator truth is read here after the learned controller stops.
    goal_reached = scene.placed(color)
    success = goal_reached and scene.collision_steps == 0
    if success:
        reason = "placed" if reason == "horizon" else reason
    elif reason == "horizon":
        reason = "goal_not_reached"
    return dict(**asdict(trial), instruction=TASKS[trial.task], profile_config=config,
                mode="expert" if actor is None else actor.mode, recovery_enabled=recovery,
                retry_tick=retry, success=success, goal_reached=goal_reached, reason=reason, control_ticks=scene.steps,
                collision_ticks=scene.collision_steps, inference_ns=latencies, wall_ms=elapsed / 1e6,
                final_xyz=scene.object_xyz(color).tolist(), interventions=scene.interventions,
                visual_control=actor is not None and actor.mode != "state",
                oracle_in_policy=actor is None or actor.mode == "state",
                verifier="simulator_state_after_control", attempts=attempts, commands=commands)


def summarize(rows):
    retry = [row for row in rows if row["retry_tick"] is not None]
    generalization = [row for row in rows if row["profile"] != "test-position" and row["fault"] == "none"]
    latencies = [ns for row in rows for ns in row["inference_ns"]]
    return dict(n=len(rows), successes=sum(row["success"] for row in rows),
                task_success_rate=sum(row["success"] for row in rows) / len(rows),
                generalization_rate=sum(row["success"] for row in generalization) / len(generalization)
                if generalization else None,
                collision_rate=sum(row["collision_ticks"] > 0 for row in rows) / len(rows),
                recovery_count=len(retry), recovery_successes=sum(row["success"] for row in retry),
                recovery_rate=sum(row["success"] for row in retry) / len(retry) if retry else None,
                latency_p50_ms=float(np.percentile(latencies, 50) / 1e6) if latencies else None,
                latency_p95_ms=float(np.percentile(latencies, 95) / 1e6) if latencies else None)


def evaluate(checkpoints: Path, output: Path, trials: int, device: str):
    import torch
    from .vision_train import Actor, CORE_SEEDS, MODES
    from .vision_waypoint import WaypointActor

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    cases = [Trial(profile, base + index, index % 2, fault)
             for profile, base, fault in SUITE for index in range(trials)]
    variants = {"expert": (None, False)}
    checkpoint_hashes = {}
    for name in [*(f"{mode}-{seed}" for mode in MODES for seed in CORE_SEEDS), "rgbd-small", "rgbd-fixed"]:
        checkpoint = checkpoints / name / "best.pt"
        checkpoint_hashes[name] = file_hash(checkpoint)
        variants[name] = (Actor(checkpoint, device), False)
        if name in {f"rgbd-{seed}" for seed in CORE_SEEDS}:
            variants[f"{name}-recovery"] = (variants[name][0], True)
    waypoint = checkpoints / "waypoint-7" / "best.pt"
    if waypoint.exists():
        checkpoint_hashes["waypoint-7"] = file_hash(waypoint)
        variants["waypoint-7"] = (WaypointActor(waypoint, device), False)
    write_json(output / "protocol.json", dict(cases=[asdict(case) for case in cases], variants=list(variants),
               checkpoint_sha256=checkpoint_hashes,
               horizon=HORIZON, intervention_ticks=FAULT_TICKS, seed_family=list(CORE_SEEDS),
               inference_device=device, mujoco=mujoco.__version__, platform=platform.platform()))
    summary = {}
    with ExitStack() as stack, (output / "rollouts.jsonl").open("w", encoding="utf-8") as stream:
        scenes = {}
        for name, (actor, recovery) in variants.items():
            rows = []
            for trial in cases:
                geometry = PROFILES[trial.profile].geometry
                if geometry not in scenes:
                    scenes[geometry] = stack.enter_context(EvaluationScene(geometry))
                row = rollout(scenes[geometry], trial, actor, recovery)
                row["variant"] = name
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
            stream.flush()
            summary[name] = dict(all=summarize(rows), scenarios={
                f"{profile}/{fault}": summarize([row for row in rows if row["profile"] == profile and row["fault"] == fault])
                for profile, _, fault in SUITE})
            print(f"{name}: {summary[name]['all']['successes']}/{len(cases)}", flush=True)
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", default=6, type=int)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if not 2 <= args.trials <= 24:
        parser.error("Use 2–24 trials per scenario")
    evaluate(args.checkpoints, args.output, args.trials, args.device)
