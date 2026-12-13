# RoboForge 3.0 Robotics AI Runtime

ROS 2 Jazzy connects the frozen MuJoCo Panda scene to a C++20 waypoint policy running ONNX Runtime CPU. The migrated waypoint-7 policy makes one calibrated RGB-D prediction at the beginning of each episode. Its eight waypoints then execute on the original stage schedule. The execution loop checks fresh feedback before each tick and stops on faults. The policy does not replan from later images. The runtime is for simulation on Linux/WSL2 and uses soft wall-clock deadlines.

```mermaid
flowchart LR
    A["Action client"] --> B["C++ RunPolicy Action server"]
    C["MuJoCo Panda / ROS 2 bridge"] -->|Synchronized RGB-D and joint feedback| B
    B --> D["C++ calibration and feature extraction"]
    D --> E["ONNX Runtime CPU / waypoint-7"]
    E --> B
    B -->|Episode, tick, expiry, joint targets| C
    C --> F["PandaSim servo and contact checks"]
    F --> C
    C --> G["ROS 2 joint states, images, camera info, TF"]
    G --> H["rosbag2 / MCAP"]
    B --> H
    C --> I["Independent simulator placement verifier"]
```

## Source audit and ownership

| Source | Existing behavior and implications |
| --- | --- |
| `roboforge/runtime.py` | The v0.1 rule planner checks the instruction, then runs the eight pick-and-place phases. Retries and object re-localization are teacher/runtime logic. The migrated waypoint actor reuses the phase timing but receives no privileged source coordinates. |
| `roboforge/sim.py` | Owns the Menagerie Panda and 12 MuJoCo substeps of 2 ms per servo tick. It clips actuator targets, rate-limits the seven arm targets, and detects unexpected contact. The ROS bridge reuses it directly. |
| `roboforge/vision_waypoint.py` | Backprojects calibrated metric depth, masks tabletop points in the task lane, and feeds five features into a 5–64–64–64 MLP. The fitted output has seven denormalized joint targets and a binary gripper command per stage. Two frozen holdout scenes failed initial localization. |
| `roboforge/vision_eval.py` | Gives the actor sensor data but retains ground truth for the placement oracle and fixed-tick interventions. The 36 published cases include camera shift, occlusion, appearance, dynamics, relocation at tick 28, and slip at tick 86. |
| `roboforge/vision_lerobot.py` | Exports LeRobot v3 with Parquet image features and float32 metric depth. It preserves original 96 ms timestamps in `source_time_s`, although LeRobot uses a nominal integer 10 Hz. Export checks boundary frames and remains independent of the actor. |
| `vision_scene.py`, `vision_data.py`, `vision_train.py`, `learning.py` | Separate calibrated scene profiles, synchronized expert rows, the direct RGB/RGB-D/chunk models, and the old state BC path. The direct and chunk models scored 0/36 per core seed in the frozen evaluation. |
| `benchmark.py`, `planner.py`, `data.py`, demo/console modules | The older benchmark exercises recoveries with separate seeds. The planner and optional language probe are outside the low-level loop. Video/console and dataset utilities consume traces and do not publish commands. |

The checked dataset archive contains 192 episodes and 9,780 synchronized rows, including 24 failed demonstrations. It has 144 training, 16 validation and 32 test demonstration episodes. The 36 online benchmark tasks are independently seeded. The hashes in the original release were matched before loading the frozen assets. The new project code is `robotics_runtime/`, the six new Python runtime/evaluation modules, and the runtime workflow. Menagerie meshes, MuJoCo Python bindings, the ROS middleware, and ONNX Runtime are upstream. The branch retains the original release tags and dataset/report histories. [Frozen experiment report](vision-learning.md) · [Dataset card](vision-dataset.md) · [Asset attribution](../THIRD_PARTY.md)

## Upstream references and integration choices

| Component | Stable target and resolved revision | License, dependencies and integration |
| --- | --- | --- |
| ROS 2 Jazzy | LTS for Ubuntu 24.04 x86-64. Tested RoboStack package lock, including rclcpp 28.1.22, in `robotics_runtime/environment/pixi.lock`. | Uses rclcpp, rclpy, rosidl, Fast DDS, TF2 and rosbag2/MCAP. [Jazzy packages](https://index.ros.org/packages/page/1/time/?distro=jazzy) |
| ros2_control | Jazzy 4.50.0, `1089078218e6fa392020dc711c46129639cef7fc` | Apache-2.0. Controller manager, lifecycle hardware interfaces, resource manager, plugins and transmission/limit packages. Reviewed as the standard-control alternative. [Source](https://github.com/ros-controls/ros2_control/tree/1089078218e6fa392020dc711c46129639cef7fc) · [Package index](https://index.ros.org/p/ros2_control/) |
| mujoco_ros2_control | Upstream tag 0.1.5 resolves to `aadddefd388bf14870a4f50ea07b04d73094b39f`. The verified Jazzy package candidate was 0.1.4, upstream `3067827c09ca9eeefd33b960a127d46599466752`. | Apache-2.0. The system plugin wraps MuJoCo and ros2_control, with sensor plugins and demos. The verified route for frozen parity is the repository’s existing Panda scene and actuator implementation. The standard plugin was assessed as an optional alternative. [Jazzy package index](https://index.ros.org/p/mujoco_ros2_control/) · [Jazzy integration guide](https://control.ros.org/jazzy/doc/mujoco_ros2_control/doc/index.html) |
| MoveIt 2 | Jazzy LTS 2.12.4, `1ade0e9dcf50dbbbc3a984b995c786cf12736235` | BSD-3-Clause. MoveIt Core, planning scene, planning pipelines and `move_group` depend on robot descriptions, TF, collision checking and controller integration. Waypoint-7 emits joint targets directly, so planning is outside this implementation. [Pinned source](https://github.com/moveit/moveit2/tree/2.12.4) · [Release matrix](https://moveit.ai/about/distribution/) |
| MuJoCo | 3.3.7, `f1d45bd5422c74beddfb0d1deb590a02583d21de` | Apache-2.0. Original model/scene and metrics stay comparable. GLFW/Xvfb provides headless rendering. [MuJoCo source](https://github.com/google-deepmind/mujoco/tree/3.3.7) |
| ONNX Runtime | 1.32.0, `fab30a46491a40f5e4c968b80e8a59acbbb91b53` | MIT. Uses the official Linux x86-64 CPU SDK through its C++ session/tensor API. The exported ONNX graph uses FP32 and opset 17. The CPU SDK and frozen checkpoint archive are SHA-256-checked by `assets.sh`. [Release](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) · [License](https://github.com/microsoft/onnxruntime/blob/v1.32.0/LICENSE) |

The WSL driver 572.83 reported CUDA 12.8 support. The selected ORT CPU distribution lists CPU and Azure providers. Its matching CUDA plugin is an independent deployment path and uses a CUDA 13 generation package. No CUDA or TensorRT result is reported here. [CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider) · [TensorRT compatibility](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

## Interface contract

| Endpoint | Contract |
| --- | --- |
| `/prepare` | Selects profile, seed, lane and scenario fault. Creates a fresh episode ID, resets scene, and renders an initial sensor frame. Declines requests while a previous episode is armed or running. |
| `/rgbd` | Reliable, transient-local snapshot of aligned `rgb8` and little-endian `32FC1` metric depth, 80×64, plus MuJoCo camera world pose and focal length. |
| `/camera/*`, `/tf`, `/joint_states` | Separate native ROS messages. Camera optical axes are x right, y down, z forward. MuJoCo camera pose uses x right, y up, view along −z. TF publishes world-relative arm bodies and TCP. Arm positions are radians and finger positions are metres. |
| `/control_feedback` | Reliable, transient-local snapshot of episode, tick, lane, joint positions, actuator limits and latched stop reason. |
| `/run_policy` | One goal, with separate goal and model-inference budgets. One bounded in-flight inference. New goals are blocked until an overdue worker exits. Result status distinguishes completion, abort and cancellation. |
| `/servo_command` | Seven absolute arm positions and one gripper actuator demand (0 closed or 255 open), bound to the current episode and tick. Broadcast hold with the same episode latches stop. The bridge validates finite actuator-safe values and expires the command after 120 ms, including immediately before application. |
| `/score` | Terminal hold state, placement/collision oracle, counters, raw control intervals and final object position. The policy does not subscribe to the oracle. |

The bridge and policy share the Linux monotonic clock of one WSL instance. Steady timestamps enforce freshness and deadlines, while ROS header stamps support visualization and bag tooling. The bridge stops after 250 ms without accepted commands. The policy stops after 350 ms without usable feedback or RGB-D. Hold latches the current measured arm reference, retains the gripper target, and stops advancing the simulation. A new episode explicitly resets the latch. This sim-hold behavior does not provide a hardware emergency stop. An action can complete its scheduled trajectory while the independent placement test fails.

## Reproduce

Use Ubuntu 24.04 x86-64, Pixi 0.86.0, Xvfb and Mesa. Keep the Pixi prefix, build tree and downloaded SDK on the Linux filesystem. Run from the repository root.

```bash
rf_home=$(mktemp -d)
cp robotics_runtime/environment/{pixi.toml,pixi.lock} "$rf_home/"
rf_manifest="$rf_home/pixi.toml"
pixi install --locked --manifest-path "$rf_manifest"
pixi run --locked --manifest-path "$rf_manifest" python -m pip install \
  --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
pixi run --locked --manifest-path "$rf_manifest" python -m pip install \
  -r robotics_runtime/environment/requirements.txt
pixi run --locked --manifest-path "$rf_manifest" bash \
  robotics_runtime/scripts/regression.sh "$rf_home/run"
```

Pass `--quick` to the final script to use two ROS task cases while retaining the CPU parity suite and fault checks. The run writes its logs, ONNX file, raw paired results, ROS intervals, faults, MCAP and two RGB camera captures under the selected run directory.

The `roboforge.ros_evaluate` CLI also accepts `--faults-only` for an independent fault run. Each recovery attempt uses a fresh episode ID. The report retains up to three attempts, including any failed recovery, and requires a completed placement before the next fault.

For an interactive launch, enter the same Pixi environment, source `$rf_home/run/install/local_setup.bash`, and run the following in a terminal. From another terminal in the same environment and overlay, use `ros2 service call /prepare roboforge_runtime/srv/Prepare` with a profile such as `test-position`, an integer seed, task 0 or 1, and both faults set to `none`. Immediately send the returned episode via `ros2 action send_goal /run_policy roboforge_runtime/action/RunPolicy` with `timeout_ms: 12000` and `inference_budget_us: 200000`. The automated driver is the deterministic route for repeated preparation and scoring.

```bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
xvfb-run -a ros2 launch roboforge_runtime runtime.launch.py model:="$rf_home/run/waypoint.onnx"
```

With the overlay active, replay sensor and diagnostic topics on a separate ROS domain, with the actuator subscriber absent. Run the offline diagnostic to correlate recorded command responses to feedback ticks.

```bash
export ROS_DOMAIN_ID=73
ros2 bag info "$rf_home/run/ros/trajectory"
ros2 bag play "$rf_home/run/ros/trajectory" --topics /rgbd /joint_states /tf /control_feedback
python -m roboforge.bag_diagnose "$rf_home/run/ros/trajectory" "$rf_home/run/diagnostics.json"
```
