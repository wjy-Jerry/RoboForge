# RoboForge

RoboForge is a MuJoCo Franka Panda platform for language-driven manipulation,
imitation learning, and reproducible policy evaluation. Development concluded
with the frozen [v0.2.0-rc1 research candidate](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.2.0-rc1).
[v0.1.0](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.1.0) is the stable release.

This branch adds the [Robotics AI Runtime 3.0](docs/runtime3.md), with a Jazzy Action node, C++ ONNX policy, and Panda simulation tests. See the [résumé and interview notes](docs/runtime3-career.md) for the measured project scope.

The [control latency experiment](docs/runtime-latency.md) profiles the full ROS path and tests asynchronous RGB-D on the frozen holdout protocol.

![Learned RGB-D waypoint execution, with actual policy camera, metric depth and joint commands](evidence/vision/demo-success/demo.gif)

This recording uses the learned RGB-D waypoint policy and a fixed external
skill schedule on a validation seed. The [direct RGB-D CNN failure recording](evidence/vision/demo-failure/demo.gif)
shows a separate run on that same seed. The [offline experiment console](https://github.com/wjy-Jerry/RoboForge/releases/download/v0.2.0-rc1/vision-experiment-console.html)
includes both recordings, action traces, training curves, and scenario filters.

## Vision results

The candidate collected 192 synchronized RGB-D expert episodes, including
24 failures, and retained all 684 benchmark rollouts. Each evaluation variant
ran on the same 36 held-out scenarios.

| Policy | Successful held-out rollouts |
|---|---:|
| State MLP BC with privileged simulator inputs and external phase | 17/36, 16/36, 20/36 across three training seeds |
| Direct RGB CNN, RGB-D CNN, and lightweight RGB-D action-chunk CNN | 0/36 for every architecture and training seed |
| Calibrated RGB-D waypoint BC with fixed external skill timing | 16/36 in one training run |

### Known limitations

- The waypoint model uses an initial camera view and executes a fixed sequence.
  It completed 6/6 position cases, 6/6 color/geometry cases, and 4/6 shifted-camera
  cases. It completed 0/6 in each of the low-friction cylinder, relocation, and
  grasp-slip groups.
- The direct CNNs use images, robot proprioception, the previous command, and a
  task code. Their held-out task success was zero. The recovery variants ran
  108 trials, attempted one retry, and recorded zero successful recoveries.
- Simulator state is used by the expert, privileged state baseline, fault
  injection, and post-rollout success checks. The evaluation covers a simulated
  Panda and single-object sorting into lane-specific targets.

[Experiment report and reproductions](docs/vision-learning.md) ·
[Benchmark summary](evidence/vision/benchmark/summary.json) ·
[Raw rollout logs](evidence/vision/benchmark/rollouts.jsonl.gz) ·
[Training logs](evidence/vision/training)

## Downloads

| Asset | What it contains |
|---|---|
| [RGB-D dataset](https://github.com/wjy-Jerry/RoboForge/releases/download/v0.2.0-rc1/vision-dataset-v1.zip) | Episode archives, splits, scene configurations, and failure labels. See the [dataset card](docs/vision-dataset.md). |
| [Policy checkpoints](https://github.com/wjy-Jerry/RoboForge/releases/download/v0.2.0-rc1/vision-checkpoints-rc1.zip) | 15 trained checkpoints and their training logs |
| [SHA-256 checksums](https://github.com/wjy-Jerry/RoboForge/releases/download/v0.2.0-rc1/vision-assets-sha256.txt) | Dataset and checkpoint archive verification |

## Quick Start

Use Python 3.10 in an activated virtual environment. The waypoint demo runs
on CPU with an OpenGL rendering context.

```sh
git clone --depth 1 --branch v0.2.0-rc1 https://github.com/wjy-Jerry/RoboForge.git
cd RoboForge
python -m pip install -e ".[test]"
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1"
roboforge demo --instruction "sort red then blue" --seed 4
```

The preceding block runs the v0.1 scripted sorting smoke test. Save the
[checkpoint archive](https://github.com/wjy-Jerry/RoboForge/releases/download/v0.2.0-rc1/vision-checkpoints-rc1.zip)
in the checkout and run the learned v0.2 waypoint policy. The command writes
the validation recording to `runs/vision-demo/demo.gif` and its trace to
`runs/vision-demo/trace.json`.

```sh
python -m zipfile -e vision-checkpoints-rc1.zip runs
python -m roboforge.vision_demo runs/checkpoints/waypoint-7/best.pt runs/vision-demo --waypoint
```

Run `python -m pytest -ra` on native Windows with a working OpenGL driver.
On headless Linux with Mesa and Xvfb, prefix the vision demo and the test
command with `xvfb-run -a`. GitHub Actions exercises rendering on Linux and
runs the non-rendering suite on its Windows runners.

## Project guide

| Deliverable | Location |
|---|---|
| Architecture and design decisions | [Architecture](docs/architecture.md) |
| Framework research and platform probes | [Technology selection](docs/technology.md) |
| v0.1 runtime, original Quick Start, and 280-run benchmark | [Stable README](https://github.com/wjy-Jerry/RoboForge/blob/v0.1.0/README.md) · [Original report](docs/results.md) |
| v0.1 stable and v0.2 experimental history | [Stable branch](https://github.com/wjy-Jerry/RoboForge/tree/stable/v0.1) · [Vision branch](https://github.com/wjy-Jerry/RoboForge/tree/feat/vision-policy-learning) |
| Résumé material and source-based interview questions | [Career package](docs/career.md) |
| Asset attribution | [Third-party assets](THIRD_PARTY.md) |

Licensed under [Apache 2.0](LICENSE).
