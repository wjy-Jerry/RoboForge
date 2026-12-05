# RoboForge

## v0.2.0-rc1 · Vision policy evaluation

The vision candidate adds 192 synchronized RGB-D expert episodes, CUDA-trained
state and image policy baselines, learned action chunks, calibrated RGB-D waypoint
imitation, and a fixed 684-rollout benchmark. The three direct CNN policy
families reached 0/36 per training seed. The RGB-D waypoint model completed
16/36 using an external skill schedule and camera-derived targets. The released
recordings show a successful waypoint rollout and an unsuccessful direct CNN run.

[Vision report and Quick Start](docs/vision-learning.md) ·
[Dataset card](docs/vision-dataset.md) ·
[Raw benchmark](evidence/vision/benchmark/rollouts.jsonl.gz) ·
[v0.2.0-rc1 assets](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.2.0-rc1)

![Learned RGB-D waypoint execution, with actual policy camera, metric depth and joint commands](evidence/vision/demo-success/demo.gif)

## v0.1 runtime and original benchmark

RoboForge runs a simulated Franka Panda from a language instruction through a typed
sort plan, contact-based manipulation, failure diagnosis and optional retry. It
records expert episodes and trains a small PyTorch behavior cloning policy that
executes in fresh MuJoCo episodes.

![A recorded RGB-D pick, recovery and two-cube sort](evidence/demo/demo.gif)

## Quick start

Use Python 3.10–3.12. The default demo uses a deterministic planner and CPU physics.

```sh
python -m pip install -e ".[test]"
roboforge demo --instruction "sort red then blue" --seed 4
python -m pytest -q
```

Headless Linux can use `xvfb-run -a python -m pytest -q` with Mesa and Xvfb installed.
On native Windows with a working OpenGL driver, use the commands as shown. To record
the RGB-D failure and recovery sequence in the GIF, run the following.

```sh
roboforge demo --instruction "sort red then blue" --seed 9240 --perception rgbd --perturbation relocate --output runs/demo
roboforge demo --seed 4 --snapshot runs/pause.json --pause-after 1
roboforge demo --resume runs/pause.json
```

The rule grammar accepts `sort red`, `sort blue`, `sort both`, either two-color
ordering, and commands such as `分拣红色再蓝色`. An optional local Qwen planner scores
five typed choices, including rejection. A model failure appears in the trace.
The RGB-D mode localizes colored cubes from pixels and metric depth. It uses
simulator state for grasp and placement verification. State mode also reads
simulator object positions for control and is a **privileged-state baseline**.

## Selected results

| Variant | Nominal | Wide | Relocation | Grasp slip | Occlusion | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rule, state, no retry | 8/8 | 8/8 | 0/8 | 0/8 | 8/8 | 24/40 |
| Rule, state, recovery | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 40/40 |
| Rule, RGB-D, recovery | 8/8 | 6/8 | 6/8 | 8/8 | 0/8 | 28/40 |
| Local Qwen, state, no retry | 6/8 | 6/8 | 0/8 | 0/8 | 6/8 | 18/40 |
| Local Qwen, state, recovery | 6/8 | 6/8 | 6/8 | 6/8 | 6/8 | 30/40 |
| State BC, 50 demonstrations | 8/8 | 8/8 | 0/8 | 0/8 | 8/8 | 24/40 |
| State BC, 10 demonstrations | 8/8 | 8/8 | 0/8 | 0/8 | 8/8 | 24/40 |

Eight held-out seeds per scenario and 280 scheduled runs. The local language model
was correct on three of four distinct benchmark instructions. The environment
repeats those instructions across seeds. See the [protocol](evidence/benchmark/protocol.json),
[episode logs](evidence/benchmark/episodes.jsonl) and [results](docs/results.md).

## Project guide

| Deliverable | Location |
|---|---|
| Architecture and design decisions | [Architecture](docs/architecture.md) |
| Framework research and platform probes | [Technology selection](docs/technology.md) |
| Dataset, training and benchmark reproduction | [Experiment report](docs/results.md) |
| Offline replay and comparison | [Experiment console source](roboforge/console.py) |
| Résumé material and source-based interview questions | [Career package](docs/career.md) |
| Asset attribution | [Third-party assets](THIRD_PARTY.md) |

Open the generated HTML console locally for replay, skill attempts, camera views,
scenario comparisons and training curves. The repository contains the source,
logs, manifests and simulation media. Experiments generate data and checkpoints
in local run folders.

```sh
roboforge console evidence/demo evidence/benchmark/summary.json evidence/training.png runs/console.html
roboforge replay evidence/demo/trajectory.npz runs/demo-replay.gif
```

Licensed under [Apache 2.0](LICENSE).
