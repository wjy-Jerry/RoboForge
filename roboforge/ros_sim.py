"""ROS 2 bridge for the frozen RoboForge Panda simulation and evaluator."""
import math
import secrets
from time import monotonic_ns

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import Pose, TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.clock import Clock, ClockType
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster

from roboforge_runtime.msg import Feedback, Frame, ServoCommand
from roboforge_runtime.srv import Prepare, Score

from .runtime import DURATIONS
from .sim import COLORS
from .vision_eval import FAULT_TICKS, EvaluationScene, Trial
from .vision_scene import IMAGE_SIZE, PROFILES, STRIDE

CONTROL_SEC = 0.024
COMMAND_TTL_NS = 120_000_000
FUTURE_TOLERANCE_NS = 25_000_000
COMMAND_WATCHDOG_NS = 250_000_000
ARM_WINDOW_NS = 5_000_000_000
INJECT_AT = 12
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
OPTICAL_FRAME = "learning_optical"
WORLD = "world"


class PandaBridge(Node):
    def __init__(self):
        super().__init__("panda_sim")
        snapshot = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.frames = self.create_publisher(Frame, "rgbd", snapshot)
        self.feedback = self.create_publisher(Feedback, "control_feedback", snapshot)
        self.rgb = self.create_publisher(Image, "camera/rgb/image_raw", 10)
        self.depth = self.create_publisher(Image, "camera/depth/image_raw", 10)
        self.info = self.create_publisher(CameraInfo, "camera/camera_info", 10)
        self.joints = self.create_publisher(JointState, "joint_states", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(ServoCommand, "servo_command", self.accept, 10)
        self.create_service(Prepare, "prepare", self.prepare)
        self.create_service(Score, "score", self.score)
        self.timer = self.create_timer(CONTROL_SEC, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.scenes = {}
        self.scene = None

    def prepare(self, request, response):
        if self.scene is not None and not self.stop_reason:
            response.detail = "episode_active"
            return response
        if (request.profile not in PROFILES or request.task not in (0, 1)
                or request.scene_fault not in {"none", *FAULT_TICKS}
                or request.transport_fault not in {"none", "sensor_loss", "communications"}):
            response.detail = "invalid_trial"
            return response
        trial = Trial(request.profile, request.seed, request.task, request.scene_fault)
        geometry = PROFILES[trial.profile].geometry
        if geometry not in self.scenes:
            self.scenes[geometry] = EvaluationScene(geometry)
        self.scene = self.scenes[geometry]
        self.config = self.scene.prepare(trial)
        self.episode = secrets.randbits(63) or 1
        self.transport_fault = request.transport_fault
        self.pending = None
        self.stop_reason = ""
        self.armed_at = monotonic_ns()
        self.last_control = None
        self.last_frame = 0
        self.intervals = []
        self.stale_commands = self.invalid_commands = self.dropped_commands = self.missing_periods = 0
        self.hold_position = None
        response.ready = True
        self.publish_frame()
        self.publish_state(self.get_clock().now().to_msg())
        self.armed_at = monotonic_ns()
        response.episode = self.episode
        return response

    def score(self, request, response):
        if self.scene is None or request.episode != self.episode or not self.stop_reason:
            return response
        s = self.scene
        color = COLORS[s.trial.task]
        response.ready = True
        response.ticks = s.steps
        response.placed = s.placed(color)
        response.collision_ticks = s.collision_steps
        response.stop_reason = self.stop_reason
        response.stale_commands = self.stale_commands
        response.invalid_commands = self.invalid_commands
        response.dropped_commands = self.dropped_commands
        response.missing_periods = self.missing_periods
        response.actuator_hold = bool(np.array_equal(s.data.ctrl, self.hold_position))
        response.control_intervals_ns = self.intervals
        response.final_xyz = s.object_xyz(color).tolist()
        return response

    def current(self, command):
        age = monotonic_ns() - command.monotonic_ns
        return -FUTURE_TOLERANCE_NS <= age <= COMMAND_TTL_NS

    def accept(self, command):
        s = self.scene
        if s is None or self.stop_reason or command.episode != self.episode:
            return
        if self.transport_fault == "communications" and s.steps >= INJECT_AT:
            self.dropped_commands += 1
            return
        if not self.current(command) or (not command.hold and command.tick != s.steps):
            self.stale_commands += 1
            return
        if command.hold:
            self.stop(command.reason or "hold_requested")
            return
        position = np.asarray(command.position, dtype=float)
        if (not np.isfinite(position).all() or (position < s.low - 1e-6).any()
                or (position > s.high + 1e-6).any() or position[7] not in (0, 255)):
            self.invalid_commands += 1
            self.stop("invalid_command")
            return
        if self.pending is None:
            self.pending = command

    def stop(self, reason):
        self.pending = None
        self.stop_reason = reason
        s = self.scene
        hold = np.clip(np.r_[s.data.qpos[:7], s.data.ctrl[7]], s.low, s.high)
        s.data.ctrl[:] = hold
        self.hold_position = hold
        self.publish_state(self.get_clock().now().to_msg())

    def tick(self):
        s = self.scene
        if s is None or self.stop_reason:
            return
        now = monotonic_ns()
        if self.pending is None:
            if self.last_control is None:
                if now - self.armed_at >= ARM_WINDOW_NS:
                    self.stop("arming_timeout")
                elif now - self.last_frame >= 96_000_000:
                    self.publish_state(self.get_clock().now().to_msg())
                    self.publish_frame()
            else:
                self.missing_periods += 1
                if now - self.last_control >= COMMAND_WATCHDOG_NS:
                    self.stop("command_watchdog")
            return
        command, self.pending = self.pending, None
        if not self.current(command):
            self.stale_commands += 1
            return
        if self.last_control is not None:
            self.intervals.append(now - self.last_control)
        self.last_control = now
        s.step(command.position, COLORS[s.trial.task])
        if s.last_collision:
            self.stop("unexpected_contact")
            return
        # Allow the action to receive the final tick and confirm its terminal state.
        self.publish_state(self.get_clock().now().to_msg())
        if s.steps % STRIDE == 0 and s.steps < sum(DURATIONS):
            self.publish_frame()

    def publish_state(self, stamp):
        s = self.scene
        self.feedback.publish(Feedback(
            header=Header(stamp=stamp, frame_id=WORLD), monotonic_ns=monotonic_ns(), episode=self.episode, tick=s.steps,
            task=s.trial.task, position=s.data.qpos[:9].tolist(),
            lower=s.low.tolist(), upper=s.high.tolist(), stopped=bool(self.stop_reason),
            stop_reason=self.stop_reason))
        self.joints.publish(JointState(header=Header(stamp=stamp, frame_id="panda_link0"), name=JOINTS,
                                     position=s.data.qpos[:9].tolist(), velocity=s.data.qvel[:9].tolist()))

        def transform(frame, position, quaternion):
            t = TransformStamped(header=Header(stamp=stamp, frame_id=WORLD), child_frame_id=frame)
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, position)
            t.transform.rotation.w, t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z = (
                map(float, quaternion))
            return t

        body_names = [(f"panda_link{i}", f"link{i}") for i in range(8)]
        body_names.extend((f"panda_{name}", name) for name in ("hand", "left_finger", "right_finger"))
        transforms = [transform(label, s.data.body(body).xpos, s.data.body(body).xquat)
                      for label, body in body_names]
        tcp_quat = np.empty(4)
        mujoco.mju_mat2Quat(tcp_quat, s.data.site_xmat[s.tcp])
        transforms.append(transform("panda_tcp", s.data.site_xpos[s.tcp], tcp_quat))
        w, x, y, z = self.config["camera_quaternion"]
        transforms.append(transform(OPTICAL_FRAME, self.config["camera_position"], (-x, w, z, -y)))
        self.tf.sendTransform(transforms)

    def publish_frame(self):
        s = self.scene
        if self.transport_fault == "sensor_loss" and s.steps >= INJECT_AT:
            return
        rgb, depth, _ = s.sensors()
        height, width = IMAGE_SIZE
        focal = height / (2 * math.tan(math.radians(43) / 2))
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=OPTICAL_FRAME)
        rgb_msg = Image(header=header, height=height, width=width, encoding="rgb8", step=3*width,
                        data=rgb.tobytes())
        depth_msg = Image(header=header, height=height, width=width, encoding="32FC1", step=4*width,
                          data=depth.astype("<f4", copy=False).tobytes())
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = self.config["camera_position"]
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z = (
            self.config["camera_quaternion"])
        cx, cy = (width - 1) / 2, (height - 1) / 2
        info = CameraInfo(header=header, width=width, height=height, distortion_model="plumb_bob",
                          d=[0.] * 5, k=[focal, 0., cx, 0., focal, cy, 0., 0., 1.],
                          r=[1., 0., 0., 0., 1., 0., 0., 0., 1.],
                          p=[focal, 0., cx, 0., 0., focal, cy, 0., 0., 0., 1., 0.])
        self.rgb.publish(rgb_msg)
        self.depth.publish(depth_msg)
        self.info.publish(info)
        self.frames.publish(Frame(header=header, monotonic_ns=monotonic_ns(), episode=self.episode, tick=s.steps, rgb=rgb_msg,
                                  depth=depth_msg, camera=pose, focal_px=focal))
        self.last_frame = monotonic_ns()

    def destroy_node(self):
        for scene in self.scenes.values():
            scene.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = PandaBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
