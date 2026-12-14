"""Run actual DDS/MuJoCo episodes, fault injections and rosbag2 capture."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, monotonic_ns

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_prefix
import numpy as np
from PIL import Image, ImageDraw
import psutil
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosidl_runtime_py.convert import message_to_ordereddict
from std_msgs.msg import Header

from roboforge_runtime.action import RunPolicy
from roboforge_runtime.msg import Feedback, Frame, ServoCommand
from roboforge_runtime.srv import Prepare, Score

from .data import write_json
from .runtime import DURATIONS
from .vision_eval import Trial

TOPICS = ("/rgbd", "/camera/rgb/image_raw", "/camera/depth/image_raw", "/camera/camera_info",
          "/joint_states", "/tf", "/control_feedback", "/servo_command")
SUCCESS = Trial("test-position", 51000, 0, "none")
RELOCATION = Trial("test-position", 55000, 0, "relocate")


def start(stack, command, log, env=None):
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True, env=env)

    def stop():
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=4)

    stack.callback(stop)
    return process


class Driver(Node):
    def __init__(self):
        super().__init__("runtime_evaluation")
        self.prepare = self.create_client(Prepare, "prepare")
        self.score = self.create_client(Score, "score")
        self.action = ActionClient(self, RunPolicy, "run_policy")
        snapshots = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Feedback, "control_feedback", self.on_feedback, snapshots)
        self.create_subscription(Frame, "rgbd", self.on_frame, snapshots)
        self.commands = self.create_publisher(ServoCommand, "servo_command", 10)
        self.feedback = None
        self.record_episode = None
        self.frames = {}

    def on_feedback(self, msg):
        self.feedback = msg

    def on_frame(self, msg):
        if msg.episode == self.record_episode:
            self.frames[msg.tick] = (msg.rgb.width, msg.rgb.height, bytes(msg.rgb.data))

    def wait(self, condition, seconds, message):
        deadline = monotonic() + seconds
        while not condition():
            if monotonic() >= deadline:
                raise TimeoutError(message)
            rclpy.spin_once(self, timeout_sec=.015)

    def result(self, future, seconds=5):
        self.wait(future.done, seconds, "ROS request timed out")
        return future.result()

    def terminals(self, episode):
        request = Score.Request(episode=episode)
        deadline = monotonic() + 6
        while monotonic() < deadline:
            score = self.result(self.score.call_async(request))
            if score.ready:
                return message_to_ordereddict(score)
            rclpy.spin_once(self, timeout_sec=.03)
        raise TimeoutError("Simulator did not latch a stop")

    def run_trial(self, trial, bridge, policy, fault="none", video=None, fault_at=12, recorder=None):
        transport = fault if fault in {"communications", "sensor_loss"} else "none"
        request = Prepare.Request(profile=trial.profile, seed=trial.seed, task=trial.task,
                                  scene_fault=trial.fault, transport_fault=transport)
        begin = monotonic()
        watched = {name: psutil.Process(proc.pid) for name, proc in (("sim", bridge), ("policy", policy))}
        if recorder is not None:
            watched["recorder"] = psutil.Process(recorder.pid)
        initial_cpu = {name: sum(proc.cpu_times()[:2]) for name, proc in watched.items()}
        rss = {name: proc.memory_info().rss for name, proc in watched.items()}
        prepared = self.result(self.prepare.call_async(request))
        if not prepared.ready:
            raise RuntimeError(f"prepare failed: {prepared.detail}")
        episode = prepared.episode
        self.frames.clear()
        self.record_episode = episode if video else None
        if fault in {"stale_command", "invalid_joint_command"}:
            stamp = self.get_clock().now().to_msg()
            command_ns = monotonic_ns() - (1_000_000_000 if fault == "stale_command" else 0)
            self.commands.publish(ServoCommand(header=Header(stamp=stamp), monotonic_ns=command_ns,
                                               episode=episode, tick=0, position=[9.0] * 7 + [255.0]))
        goal = RunPolicy.Goal(episode=episode, task=trial.task,
                              timeout_ms=140 if fault == "goal_timeout" else 12000,
                              inference_budget_us=1 if fault == "inference_timeout" else 200000)
        status, action = None, None
        if fault != "invalid_joint_command":
            accepted = self.result(self.action.send_goal_async(goal))
            if not accepted.accepted:
                raise RuntimeError("action rejected")
            completion = accepted.get_result_async()
            if fault in {"cancel", "node_exit"}:
                self.wait(lambda: self.feedback is not None and self.feedback.episode == episode
                          and self.feedback.tick >= fault_at, 4, "did not reach injection tick")
                if fault == "cancel":
                    cancel = self.result(accepted.cancel_goal_async())
                    if not cancel.goals_canceling:
                        raise RuntimeError("action cancellation was rejected")
                else:
                    os.killpg(policy.pid, signal.SIGKILL)
                    policy.wait(timeout=4)
            if fault != "node_exit":
                response = self.result(completion, 15)
                status = response.status
                action = message_to_ordereddict(response.result)
        score = self.terminals(episode)
        self.record_episode = None
        seconds = monotonic() - begin
        performance = {}
        for name, proc in watched.items():
            try:
                performance[name] = dict(cpu_percent=100 * (sum(proc.cpu_times()[:2]) - initial_cpu[name]) / seconds,
                                         rss_bytes_end=proc.memory_info().rss, rss_bytes_begin=rss[name])
            except psutil.NoSuchProcess:
                performance[name] = None
        if video:
            save_video(self.frames, trial.seed, score["stop_reason"], video)
        return dict(**asdict(trial), injected_fault=fault, episode=episode, action_status=status, action=action,
                    success=bool(status == GoalStatus.STATUS_SUCCEEDED and score["actuator_hold"]
                                 and score["placed"] and score["collision_ticks"] == 0),
                    simulation=score, wall_s=seconds, performance=performance)


def save_video(samples, seed, reason, output):
    frames = []
    ticks = sorted(samples)
    for tick in ticks:
        width, height, rgb = samples[tick]
        frame = Image.frombytes("RGB", (width, height), rgb).resize((480, 384), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 357, 480, 384), fill="#10181f")
        draw.text((12, 365), f"MuJoCo / ROS 2   seed {seed}   tick {tick}", fill="white")
        frames.append(frame)
    if not frames:
        raise RuntimeError("No live RGB frames recorded")
    draw = ImageDraw.Draw(frames[-1])
    draw.text((300, 365), reason, fill="#e2f4aa")
    durations = [24 * (b - a) for a, b in zip(ticks, ticks[1:])] + [700]
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def stats(samples):
    return {f"p{p}_ms": float(np.percentile(samples, p)) / 1e6 for p in (50, 95, 99)} if samples else {}


def summarize(rows):
    intervals = [ns for row in rows for ns in row["simulation"]["control_intervals_ns"]]
    samples = [row["action"]["inference_ns"] for row in rows if row["action"]["inference_ns"]]
    return dict(cases=len(rows), successes=sum(row["success"] for row in rows),
                stop_reasons={reason: sum(row["simulation"]["stop_reason"] == reason for row in rows)
                              for reason in sorted({row["simulation"]["stop_reason"] for row in rows})},
                inference_samples=len(samples), inference=stats(samples), period_samples=len(intervals),
                period=stats(intervals), absolute_jitter=stats([abs(ns - 24_000_000) for ns in intervals]),
                missing_periods=sum(row["simulation"]["missing_periods"] for row in rows),
                processes={name: dict(mean_cpu_percent=float(np.mean([row["performance"][name]["cpu_percent"]
                                                                     for row in rows])),
                                      max_end_rss_bytes=max(row["performance"][name]["rss_bytes_end"]
                                                            for row in rows))
                           for name in rows[0]["performance"]})


def evaluate(model, protocol, output, quick=False, bag=False, faults_only=False,
             trials_only=False, trace_dir=None, camera="worker"):
    cases = [SUCCESS, RELOCATION] if quick else [
        Trial(**case) for case in json.loads(protocol.read_text(encoding="utf-8"))["cases"]]
    if faults_only:
        cases = []
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ROBOFORGE_CAMERA=camera)
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=False)
        env["ROBOFORGE_TRACE"] = str(trace_dir.resolve())
    rclpy.init()
    driver = Driver()
    try:
        with ExitStack() as stack, (output / "rollouts.jsonl").open("w", encoding="utf-8") as raw:
            if trace_dir is not None:
                start(stack, [sys.executable, "-m", "roboforge.runtime_trace"], output / "host.log", env)
            bridge = start(stack, [sys.executable, "-m", "roboforge.ros_sim"], output / "sim.log", env)
            package = Path(get_package_prefix("roboforge_runtime"))
            node = package / "lib/roboforge_runtime/policy_node"
            command = [node, "--ros-args", "-p", f"model:={model.resolve()}"]
            policy = start(stack, command, output / "policy.log", env)
            services_ready = all(client.wait_for_service(timeout_sec=15) for client in (driver.prepare, driver.score))
            if not services_ready or not driver.action.wait_for_server(timeout_sec=15):
                raise RuntimeError("ROS services or action unavailable; inspect node logs")
            recorder = None
            if bag:
                recorder = start(stack, ["ros2", "bag", "record", "-s", "mcap", "-o",
                                         str(output / "trajectory"), "--topics", *TOPICS], output / "bag.log")
                driver.wait(lambda: driver.count_subscribers("/camera/depth/image_raw") > 0 or
                            recorder.poll() is not None, 12, "rosbag2 did not subscribe")
                if recorder.poll() is not None:
                    raise RuntimeError("rosbag2 recorder exited")
            rows = []
            for trial in cases:
                video = output / f"panda-{trial.seed}.gif" if trial in (SUCCESS, RELOCATION) else None
                row = driver.run_trial(trial, bridge, policy, video=video, recorder=recorder)
                rows.append(row)
                raw.write(json.dumps(row, allow_nan=False) + "\n")
                raw.flush()
                print(f"{trial.seed}: {row['success']} {row['simulation']['stop_reason']}", flush=True)
            if rows:
                write_json(output / "summary.json", summarize(rows))

            faults = {
                "cancel": "canceled", "goal_timeout": "goal_timeout", "inference_timeout": "inference_timeout",
                "sensor_loss": "sensor_watchdog", "communications": "command_watchdog",
                "node_exit": "command_watchdog", "stale_command": "trajectory_completed",
                "invalid_joint_command": "invalid_command",
            }
            evidence = {}
            for fault, stop in (() if trials_only else faults.items()):
                row = driver.run_trial(SUCCESS, bridge, policy, fault=fault)
                evidence[fault] = dict(fault=row)
                write_json(output / "faults.json", evidence)
                assert row["simulation"]["stop_reason"] == stop, (fault, row["simulation"]["stop_reason"])
                assert row["simulation"]["actuator_hold"], fault
                if fault == "stale_command":
                    assert row["simulation"]["stale_commands"] >= 1 and row["success"]
                elif fault == "cancel":
                    assert row["action_status"] == GoalStatus.STATUS_CANCELED
                elif fault == "inference_timeout":
                    assert row["simulation"]["ticks"] == 0
                elif fault == "communications":
                    assert row["simulation"]["dropped_commands"] >= 1
                elif fault == "invalid_joint_command":
                    assert row["simulation"]["invalid_commands"] >= 1 and row["simulation"]["ticks"] == 0
                if fault == "node_exit":
                    driver.wait(lambda: not driver.action.server_is_ready(), 40,
                                "DDS still advertises the killed action server")
                    if trace_dir is not None:
                        original_trace = trace_dir / "policy.csv"
                        original_trace.rename(trace_dir / "policy-before-restart.csv")
                    policy = start(stack, command, output / "policy-restarted.log", env)
                    if not driver.action.wait_for_server(timeout_sec=15):
                        raise RuntimeError("policy restart did not come online")
                if fault != "stale_command":
                    attempts = []
                    for _ in range(3):
                        recovered = driver.run_trial(SUCCESS, bridge, policy)
                        attempts.append(recovered)
                        evidence[fault]["recovery_attempts"] = attempts
                        write_json(output / "faults.json", evidence)
                        if recovered["success"] and recovered["simulation"]["ticks"] == sum(DURATIONS):
                            break
                    else:
                        raise RuntimeError(f"Fresh episode failed to recover after {fault}")
                print(f"fault {fault}: {stop} verified", flush=True)
            if bag and recorder.poll() is not None:
                raise RuntimeError("rosbag2 exited before evaluation finished")
            if quick and rows:
                assert any(row["success"] for row in rows)
                assert any(not row["success"] for row in rows)
    finally:
        driver.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--bag", action="store_true")
    parser.add_argument("--faults-only", action="store_true")
    parser.add_argument("--trials-only", action="store_true")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--camera", choices=("inline", "worker"), default="worker")
    args = parser.parse_args()
    if args.faults_only and args.trials_only:
        parser.error("--faults-only and --trials-only are mutually exclusive")
    evaluate(**vars(args))
