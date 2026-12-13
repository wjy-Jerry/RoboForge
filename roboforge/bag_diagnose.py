"""Read MCAP with rosbag2 and recover episode data from ROS message bodies."""
import argparse
from collections import defaultdict
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message

from roboforge_runtime.msg import Feedback, Frame, ServoCommand

from .data import write_json

TYPES = {"/control_feedback": Feedback, "/servo_command": ServoCommand, "/rgbd": Frame}


def diagnose(bag: Path, output: Path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(TYPES)))
    frames, states, commands = (defaultdict(list) for _ in range(3))
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        message = deserialize_message(raw, TYPES[topic])
        if topic == "/rgbd":
            frames[message.episode].append(message)
        elif topic == "/control_feedback":
            states[message.episode].append(message)
        else:
            commands[message.episode].append(message)

    episodes = []
    for episode, feedback in states.items():
        feedback.sort(key=lambda message: message.monotonic_ns)
        first, last = feedback[0], feedback[-1]
        # A normal command is correlated to the observation tick it answers.
        by_tick = {item.tick: item for item in reversed(feedback)}
        servo = [item for item in commands[episode] if not item.hold]
        latency_ns = [cmd.monotonic_ns - by_tick[cmd.tick].monotonic_ns
                      for cmd in servo if cmd.tick in by_tick and
                      cmd.monotonic_ns >= by_tick[cmd.tick].monotonic_ns]
        episodes.append(dict(episode=episode, task=int(first.task), last_tick=int(last.tick),
                             stop_reason=last.stop_reason, stopped=last.stopped,
                             rgbd_frames=len(frames[episode]), control_feedback=len(feedback),
                             commands=len(servo), hold_messages=len(commands[episode]) - len(servo),
                             feedback_to_command_ns=latency_ns))
    if not episodes or not any(row["rgbd_frames"] and row["commands"] and row["stopped"] for row in episodes):
        raise RuntimeError("MCAP contains no complete feedback, camera and command episode")
    write_json(output, dict(episode_count=len(episodes), episodes=episodes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    diagnose(**vars(parser.parse_args()))
