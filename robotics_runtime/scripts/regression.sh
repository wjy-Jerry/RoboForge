#!/usr/bin/env bash
set -eo pipefail

root=$(realpath -m "${1:?usage: bash robotics_runtime/scripts/regression.sh WORK_DIR [--quick]}")
shift
bash robotics_runtime/scripts/assets.sh "$root"
checkpoint=$(find "$root/checkpoints" -path '*/waypoint-7/best.pt' -print -quit)
test -f "$checkpoint"
ort="$root/onnxruntime-linux-x64-1.32.0"
colcon --log-base "$root/log" build --base-paths robotics_runtime \
  --build-base "$root/build" --install-base "$root/install" --merge-install \
  --cmake-args "-DONNXRUNTIME_ROOT=$ort" -DCMAKE_BUILD_TYPE=Release
source "$root/install/local_setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
ctest --test-dir "$root/build/roboforge_runtime" --output-on-failure
xvfb-run -a python -m pytest -ra
python -m roboforge.export_onnx "$checkpoint" "$root/waypoint.onnx"
protocol=evidence/vision/benchmark/protocol.json
xvfb-run -a python -m roboforge.compare_runtime "$checkpoint" "$root/waypoint.onnx" \
  "$root/install/lib/libroboforge_policy.so" "$protocol" "$root/paired"
xvfb-run -a python -m roboforge.ros_evaluate "$root/waypoint.onnx" "$protocol" "$root/ros" --bag "$@"
ros2 bag info "$root/ros/trajectory" > "$root/ros/bag-info.txt"
python -m roboforge.bag_diagnose "$root/ros/trajectory" "$root/ros/bag-diagnose.json"
