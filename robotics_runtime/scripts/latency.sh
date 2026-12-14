#!/usr/bin/env bash
# Run from the repository root with the built ROS overlay already sourced.
set -euo pipefail

suite=${1:?usage: bash robotics_runtime/scripts/latency.sh dev|holdout MODEL OUTPUT}
model=$(realpath "${2:?missing ONNX model}")
output=$(realpath -m "${3:?missing output directory}")
mkdir -p "$output"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"
export LP_NUM_THREADS=2
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
dev=evidence/runtime-latency/dev-protocol.json
holdout=evidence/vision/benchmark/protocol.json

run() (
  name=$1; protocol=$2; shift 2
  raw=$(mktemp -d "${TMPDIR:-/var/tmp}/roboforge-trace.XXXXXXXX")
  status=0
  xvfb-run -a python -m roboforge.ros_evaluate "$model" "$protocol" "$output/$name" \
    --trace-dir "$raw/events" "$@" || status=$?
  if [[ -d "$raw/events" && -d "$output/$name" ]]; then
    mkdir -p "$output/$name/trace"
    for file in "$raw/events/"*.csv; do
      gzip -c "$file" > "$output/$name/trace/$(basename "$file").gz"
    done
    python -m roboforge.analyze_latency "$output/$name"
  fi
  exit "$status"
)

case "$suite" in
  dev)
    run dev-inline-bag "$dev" --trials-only --camera inline --bag
    run dev-inline-no-bag "$dev" --trials-only --camera inline
    run dev-worker-fast-bag "$dev" --trials-only --camera worker --bag
    run dev-worker-fast-no-bag "$dev" --trials-only --camera worker
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp run dev-worker-cyclone-bag "$dev" --trials-only --camera worker --bag
    ;;
  holdout)
    printf '%s  %s\n' 5998d1f376d620b4c8abaac2d895b7d6f352eb903990301207e5e34d20391161 "$model" | sha256sum -c -
    printf '%s  %s\n' 1adcab6d14614d680eb6bac0b0d37bb71043a7b717e773de6a795ad05edb1f86 "$holdout" | sha256sum -c -
    run holdout-inline "$holdout" --trials-only --camera inline --bag
    run holdout-worker "$holdout" --trials-only --camera worker --bag
    run faults-worker "$holdout" --faults-only --camera worker --bag
    ;;
  *) echo "Unknown suite: $suite" >&2; exit 2 ;;
esac
