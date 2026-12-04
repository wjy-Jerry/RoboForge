"""Typed task plans, physical skills, recovery and structured episode traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from time import perf_counter
from typing import Callable

import numpy as np

from .sim import COLORS, GOALS, HALF, HOME, SUBSTEPS, PandaSim, rgbd_location

PHASES = ("approach", "descend", "close", "lift", "carry", "lower", "release", "retreat")
TRACE_PHASES = (*PHASES, "recovery_release", "recovery_park")
DURATIONS = (32, 26, 19, 25, 32, 27, 22, 25)
PERTURBATIONS = ("none", "relocate", "grasp-slip", "occlusion")
STATE_SIZE = 18 + 3 + 3 + len(PHASES)


@dataclass(frozen=True)
class Sort:
    color: str


@dataclass(frozen=True)
class Plan:
    steps: tuple[Sort, ...]

    def __post_init__(self):
        colors = [step.color for step in self.steps]
        if not colors or len(colors) != len(set(colors)) or not set(colors) <= set(COLORS):
            raise ValueError("Plan must contain distinct supported colors")

    def as_json(self):
        return [asdict(step) for step in self.steps]


def rule_plan(instruction: str) -> Plan:
    """Parse the documented positive sorting command grammar in English or Chinese."""
    pattern = (
        r"(?:sort |place )?(red|blue|both)(?:(?: then | and )(red|blue))?"
        r"|(?:分拣|放置)?(红色|蓝色|两个)(?:(?:再|然后|和)(红色|蓝色))?"
    )
    command = re.fullmatch(pattern, instruction.strip().lower().rstrip(".。"))
    if command is None:
        raise ValueError("Use 'sort red', 'sort red then blue', 'sort both', or '分拣红色再蓝色'")
    translation = {"红色": "red", "蓝色": "blue", "两个": "both"}
    colors = tuple(translation.get(label, label) for label in command.groups() if label)
    if colors == ("both",):
        colors = COLORS
    return Plan(tuple(Sort(color) for color in colors))


def state_vector(sim: PandaSim, source: np.ndarray, goal: np.ndarray, phase: int) -> np.ndarray:
    one_hot = np.zeros(len(PHASES))
    one_hot[phase] = 1
    return np.concatenate((sim.proprio(), source, goal, one_hot)).astype(np.float32)


@dataclass
class SkillResult:
    color: str
    success: bool
    reason: str
    ticks: int


class RobotSkills:
    """One sort skill assembled from pose, gripper and verification phases."""

    def __init__(self, sim: PandaSim, policy: Callable | None = None, observer: Callable | None = None,
                 event: Callable | None = None):
        self.sim = sim
        self.policy = policy
        self.observer = observer
        self.event = event or (lambda **_: None)
        self.inference_ns = []

    def execute(self, skill: Sort, source: np.ndarray, *, slip: bool = False) -> SkillResult:
        sim = self.sim
        color = skill.color
        start = sim.steps
        goal = GOALS[COLORS.index(color)]
        above = np.array([source[0], source[1], 0.175])
        pick = np.array([source[0], source[1], HALF + 0.004])
        above_goal = np.array([goal[0], goal[1], 0.175])
        place = goal + [0, 0, 0.013]
        poses = (above, pick, pick, above, above_goal, place, place, above_goal)
        apertures = (255, 255, 0, 0, 0, 0, 255, 255)
        try:
            for phase, (pose, aperture, duration) in enumerate(zip(poses, apertures, DURATIONS)):
                self.event(kind="phase", color=color, phase=PHASES[phase], tick=sim.steps)
                if self.policy is None:
                    joint = sim.ik(pose)
                    expert = np.array([*joint, aperture])
                for _ in range(duration):
                    features = state_vector(sim, source, goal, phase)
                    if self.policy is None:
                        action = expert
                    else:
                        began = perf_counter()
                        action = self.policy(features)
                        self.inference_ns.append(round((perf_counter() - began) * 1e9))
                    if self.observer is not None:
                        self.observer(sim, features, action, color, PHASES[phase])
                    sim.step(action, color)
                    if sim.last_collision:
                        return SkillResult(color, False, "unexpected_contact", sim.steps - start)
                if phase == 2 and slip:
                    previous = sim.object_xyz(color)
                    sim.set_object(color, [previous[0], previous[1] + (0.063 if color == "red" else -0.063),
                                           HALF + 0.001])
                    self.event(kind="intervention", name="grasp-slip", color=color, tick=sim.steps)
                if phase == 3 and sim.object_xyz(color)[2] < 0.075:
                    return SkillResult(color, False, "grasp_failed", sim.steps - start)
        except ValueError as error:
            self.event(kind="constraint", detail=str(error), tick=sim.steps)
            return SkillResult(color, False, "constraint_violation", sim.steps - start)
        success = sim.placed(color)
        return SkillResult(color, success, "placed" if success else "placement_failed", sim.steps - start)

    def release_and_settle(self, color: str, source: np.ndarray) -> None:
        release = np.array([*self.sim.data.ctrl[:7], 255])
        # Park the hand outside the pickup area before asking the camera for a fresh pose.
        parked = HOME.copy()
        parked[0] = -0.7 if color == "red" else 0.7
        goal = GOALS[COLORS.index(color)]
        for duration, command, phase in (
            (18, release, "recovery_release"), (38, np.array([*parked, 255]), "recovery_park")
        ):
            self.event(kind="phase", color=color, phase=phase, tick=self.sim.steps)
            for _ in range(duration):
                if self.observer is not None:
                    features = state_vector(self.sim, source, goal, PHASES.index("retreat"))
                    self.observer(self.sim, features, command, color, phase)
                self.sim.step(command, color)


def episode(sim: PandaSim, plan: Plan, seed: int, *, domain: str = "nominal",
            perturbation: str = "none", recovery: bool = True, percept: str = "state",
            planner: str = "rule", policy: Callable | None = None, observer: Callable | None = None,
            state: dict | None = None, boundary: Callable | None = None) -> dict:
    if perturbation not in PERTURBATIONS or percept not in ("state", "rgbd"):
        raise ValueError("Unsupported perturbation or perception mode")
    if state is None:
        initial = sim.reset(seed, domain)
        if perturbation == "occlusion":
            sim.occlude(plan.steps[0].color)
        events, attempts, cursor = [], [], 0
    else:
        initial, events, attempts, cursor = (state[key] for key in ("initial", "events", "attempts", "cursor"))
    locate = sim.object_xyz if percept == "state" else lambda color: rgbd_location(sim, color)
    started = perf_counter()
    start_steps = sim.steps
    skills = RobotSkills(sim, policy, observer, lambda **fields: events.append(fields))
    for index, skill in enumerate(plan.steps[cursor:], start=cursor):
        color = skill.color
        try:
            source = locate(color)
        except ValueError as error:
            attempts.append({**asdict(SkillResult(color, False, "perception_failed", 0)), "attempt": 1})
            events.append({"kind": "perception", "detail": str(error), "tick": sim.steps})
            break
        if index == 0 and perturbation == "relocate":
            sim.set_object(color, [source[0] - 0.048, source[1] + (0.055 if color == "red" else -0.055),
                                   HALF + 0.001])
            events.append({"kind": "intervention", "name": "relocate", "color": color, "tick": sim.steps})
        result = skills.execute(skill, source, slip=index == 0 and perturbation == "grasp-slip")
        attempts.append({**asdict(result), "attempt": 1})
        if not result.success and recovery:
            skills.release_and_settle(color, source)
            events.append({"kind": "replan", "color": color, "reason": result.reason, "tick": sim.steps})
            try:
                source = locate(color)
            except ValueError as error:
                events.append({"kind": "perception", "detail": str(error), "tick": sim.steps})
                result = SkillResult(color, False, "perception_failed", 0)
            else:
                result = skills.execute(skill, source)
            attempts.append({**asdict(result), "attempt": 2})
        if not result.success:
            break
        if boundary is not None and boundary(sim, {"initial": initial, "events": events,
                                                    "attempts": attempts, "cursor": index + 1}):
            return {"interrupted": True, "completed_skills": index + 1}
    elapsed = perf_counter() - started
    final = {step.color: sim.object_xyz(step.color).tolist() for step in plan.steps}
    return {
        "seed": seed, "domain": domain, "perturbation": perturbation, "recovery": recovery,
        "perception": percept, "privileged_state": percept == "state", "planner": planner,
        "policy": "bc" if policy is not None else "expert",
        "plan": plan.as_json(), "planning_success": True, "initial": initial, "final": final,
        "success": all(sim.placed(step.color) for step in plan.steps),
        "ticks": sim.steps, "collision_ticks": sim.collision_steps, "wall_s": elapsed,
        "physics_steps_per_s": (sim.steps - start_steps) * SUBSTEPS / max(elapsed, 1e-9),
        "inference_ns": skills.inference_ns, "attempts": attempts, "events": events,
    }
