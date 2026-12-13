#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -m "${1:?usage: bash robotics_runtime/scripts/assets.sh WORK_DIR}")
mkdir -p "$root"
cd "$root"
if [[ ! -f ort.tgz ]]; then
  curl -fL --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz -o ort.tgz
fi
printf '%s  %s\n' bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ort.tgz | sha256sum -c -
tar -xzf ort.tgz
if [[ ! -f vision-checkpoints-rc1.zip ]]; then
  curl -fL --retry 3 https://github.com/wjy-Jerry/RoboForge/releases/download/v0.2.0-rc1/vision-checkpoints-rc1.zip -o vision-checkpoints-rc1.zip
fi
printf '%s  %s\n' 29b85114813c564f931ba0c28f8d1cec9b31f8637661823294dd8fdce0583358 vision-checkpoints-rc1.zip | sha256sum -c -
python -m zipfile -e vision-checkpoints-rc1.zip checkpoints
find "$root/checkpoints" -path '*/waypoint-7/best.pt' -print -quit
