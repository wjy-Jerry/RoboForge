"""Record actual policy rollouts with the simulated robot and camera channels."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .data import write_json
from .vision_eval import EvaluationScene, Trial, rollout
from .vision_scene import PROFILES


def record(checkpoint: Path, destination: Path, trial: Trial, waypoint: bool = False) -> dict:
    import torch
    from .vision_train import Actor
    from .vision_waypoint import WaypointActor

    torch.set_num_threads(1)
    actor = WaypointActor(checkpoint) if waypoint else Actor(checkpoint)
    return record_actor(actor, destination, trial)


def record_actor(actor, destination: Path, trial: Trial) -> dict:
    if actor.mode == "state":
        raise ValueError("Use a vision or waypoint checkpoint for the camera demo")
    destination.mkdir(parents=True, exist_ok=False)
    frames = []
    frame_data = []
    with EvaluationScene(PROFILES[trial.profile].geometry) as scene:
        with mujoco.Renderer(scene.model, height=240, width=320) as external:
            def capture(sim, rgb, depth, proprio, command):
                external.update_scene(sim.data, camera="demo")
                view = Image.fromarray(external.render())
                picture = Image.new("RGB", (558, 306), "#131a25")
                picture.paste(view, (9, 30))
                picture.paste(Image.fromarray(rgb).resize((208, 98), Image.Resampling.NEAREST), (341, 30))
                depth_preview = np.uint8(np.clip((1.08 - depth) / 0.68, 0, 1) * 255)
                picture.paste(Image.fromarray(depth_preview).resize((208, 98), Image.Resampling.NEAREST), (341, 155))
                draw = ImageDraw.Draw(picture)
                draw.text((9, 8), f"FRANKA PANDA  |  {actor.mode.upper()}  |  TICK {sim.steps}", fill="#f2f7ff")
                draw.text((341, 135), "Policy camera · RGB", fill="#c0d3e8")
                draw.text((341, 257), "Metric depth · near is bright", fill="#c0d3e8")
                joint = " ".join(f"{value:+.2f}" for value in command[:7])
                grip = "open" if command[7] else "close"
                draw.text((9, 283), f"Joint targets (rad)  {joint}  |  gripper {grip}", fill="#bcead9")
                frames.append(picture)
                frame_data.append(dict(tick=sim.steps, joint_target=command[:7].tolist(),
                                       gripper=grip, measured_finger_gap_m=float(proprio[7:9].sum())))

            row = rollout(scene, trial, actor, capture=capture)
    if frames:
        status = "PASS" if row["success"] else "FAIL"
        last = frames[-1].copy()
        ImageDraw.Draw(last).text((9, 252), f"{status} · {row['reason']}", fill="#fff3a4")
        frames.append(last)
        frame_data.append(dict(tick=row["control_ticks"], result=row["reason"]))
        frames[0].save(destination / "demo.gif", save_all=True, append_images=frames[1:], duration=96, loop=0)
    row["frames"] = frame_data
    write_json(destination / "trace.json", row)
    print(f"{actor.mode} seed={trial.seed} success={row['success']} reason={row['reason']}")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="validation")
    parser.add_argument("--seed", type=int, default=43000)
    parser.add_argument("--task", type=int, choices=(0, 1), default=0)
    parser.add_argument("--fault", choices=("none", "relocate", "grasp-slip"), default="none")
    parser.add_argument("--waypoint", action="store_true")
    args = parser.parse_args()
    record(args.checkpoint, args.output, Trial(args.profile, args.seed, args.task, args.fault), args.waypoint)
