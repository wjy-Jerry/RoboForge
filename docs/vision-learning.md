# Vision policy learning and evaluation

## v0.1 audit

The original 10- and 50-episode State BC models selected checkpoints by
validation loss. Validation loss dropped from 0.000968 to 0.000180, and held-out
frame loss dropped from 0.000686 to 0.000166. Both models still finished 24/40
rollouts. Each finished all clean nominal and wide trials plus the state-visible
occlusion trials. Each failed both eight-episode intervention groups. The
fixed benchmark had a ceiling on the clean scenarios, while extra clean
demonstrations provided no corrective examples for the two interventions.

Frame losses were measured on expert states. Executed errors can alter the
camera image, gripper contact and subsequent robot state. State BC also benefited
from an expert phase schedule, fixed per-skill source pose and target position.
Its low loss therefore describes imitation within an expert-assigned skill.
Changing the object after localization invalidated that source. The v0.1 learned
policies had retries off, whereas the rule expert with re-localization and retry
recovered both intervention groups. That comparison does not isolate the policy
from recovery. The v0.1 RGB-D expert estimated pickup position from camera frames
and still used simulator truth for grasp-height and final-placement verification.
[Original training report](results.md) · [Original per-episode ledger](../evidence/benchmark/episodes.jsonl)

## Policy inputs and training

| Policy | Inputs at deployment | Action interface | Parameters |
|---|---|---|---:|
| State MLP | Proprioception, true picked-object position, target, external phase | One joint/gripper command per 24 ms tick | 21,768 |
| Direct RGB CNN | RGB, proprioception, previous command, task lane | One command every 96 ms | 175,928 |
| Direct RGB-D CNN | RGB, metric depth, proprioception, previous command, task lane | One command every 96 ms | 176,072 |
| Lightweight RGB-D chunks | Same as direct RGB-D | Predict four 96 ms targets, execute the first two and reobserve | 179,168 |
| Calibrated RGB-D waypoint BC | Initial RGB-D, camera calibration, task lane and proprioception | Predict eight joint/gripper targets and execute via the v0.1 skill timing schedule | 8,704 |

Direct CNN policies have no actor input for expert phase, simulator time,
object coordinates or placement status. During training, an auxiliary phase
classifier encourages the image/robot features to encode task progress. Expert
phase labels supervise this loss and never enter inference. Chunk targets are
masked at the demonstration's boundary. The waypoint policy instead uses
known camera parameters and depth backprojection, then learns a full waypoint
sequence from those visual features and demonstrations. This is a
**stage-scheduled visual policy**. It estimates from the initial view and runs
open loop at the waypoint level.

Teacher collection, the state-oracle policy, and scripted fault injection can
read simulated object coordinates. The direct vision and waypoint actors
cannot. A simulator contact monitor can stop motion. The optional direct
RGB-D recovery uses two finger positions and a sustained empty-close signal,
opens and returns to the home pose, then retries with fresh pixels. The
evaluator uses position and velocity ground truth after control. Instrumentation
records initial and final truth separately from actor observations.

The four core policies each used training seeds 7, 17 and 27 with 60 successful
randomized demonstrations, a separate 16-episode validation profile, and 26
epochs. Reference runs used Windows, PyTorch 2.9.1+cu128 and an RTX 4060 Laptop GPU.
GPU-resident data are included in allocator peaks. Policy latency is measured
on CPU for one prediction, including input conversion but excluding camera
rendering and simulation. The 18-episode and 60-fixed-episode RGB-D ablations
use training seed 7. Waypoint BC used 128 successful demonstrations across
the fixed and randomized profiles and 480 full-batch updates, also with seed 7.

| Policy | Best validation imitation loss range | Fit time range | Peak GPU allocation |
|---|---:|---:|---:|
| State MLP | 0.00081–0.00097 | 3.0–5.5 s | ~277 MiB |
| RGB CNN | 0.02073–0.02162 | 7.0–9.0 s | ~319–320 MiB |
| RGB-D CNN | 0.02050–0.02145 | 7.4–7.8 s | ~323–324 MiB |
| RGB-D chunks | 0.04701–0.04862 | 7.7–8.1 s | ~321–325 MiB |
| RGB-D waypoint | 0.00594 | 5.1 s | 17.6 MiB |

The cross-policy losses describe different conditioning and horizons. They do
not measure robustness. Full training files include per-epoch losses, validation
selection, parameter counts, wall time, reserved memory and checkpoint hashes.
[Training logs](../evidence/vision/training) · [Validation curves](../evidence/vision/training.png)

## Independent benchmark

The prerelease reports 684 runs. Each of 19 variants receives exactly the same
36 cases, six cases per scenario. The scenarios cover unseen positions, colors
and box geometry, a shifted camera with partial occlusion, lighting/friction and
cylinders, fixed-tick relocation, and fixed-tick grasp slip. Success requires a
settled placement and zero flagged unexpected contacts. Generalization is scored
on the image/geometry, camera/occlusion and dynamics scenarios without
interventions. Latencies are per network call, so the chunk and waypoint routes
make fewer calls per episode.

| Variant | Task success per seed | Generalization per seed | Collision range | CPU latency p50 |
|---|---:|---:|---:|---:|
| Privileged scripted expert | 18/36 | 12/18 | 13.9% | — |
| Privileged State MLP | 17, 16, 20 / 36 | 11, 11, 14 / 18 | 5.6–19.4% | 0.132–0.133 ms |
| Direct RGB CNN | 0, 0, 0 / 36 | 0/18 each | 16.7–72.2% | 0.738–0.981 ms |
| Direct RGB-D CNN | 0, 0, 0 / 36 | 0/18 each | 22.2–100% | 0.759–0.926 ms |
| RGB-D chunks | 0, 0, 0 / 36 | 0/18 each | 25.0–33.3% | 0.781–1.062 ms |
| RGB-D waypoint BC | 16/36 | 10/18 | 0% | 0.775 ms |

Waypoint BC reached 6/6 in positions, 6/6 in held-out appearance/geometry,
and 4/6 in camera/occlusion. It reached 0/6 in low-friction cylinder dynamics
and in each fault group. The scripted expert also reached 0/6 in those three
groups. Two waypoint cases failed initial localization. The three RGB-D
recovery variants produced one retry in 108 trials, with no successful recovery.
With 18 demonstrations, RGB-D validation loss was 0.02517. With 60 fixed-scene
demonstrations it was 0.02111. Both finished 0/36. Under these controls the
experiments show no task-success benefit from added depth, action chunks,
additional demonstrations, domain randomization or the empty-close retry.

The closed-loop records give a more specific failure signal. Across three seeds,
each single-step CNN family commanded closing in only 2/108 runs. The chunked
family did so in 98/108 and still completed none. Contacts and unreached
goals dominated the failures. An early mismatch can suppress entry into the
demonstration distribution for closing or later actions. The learned phase
auxiliary did not resolve that deployment problem. The stage-scheduled
waypoint model removed action-history feedback and succeeded on clean tasks,
but its fixed initial image could not keep up with object motion.

Four validation-only seeds exposed failures in the initial direct models before
held-out evaluation. The waypoint policy was developed using train/validation
demonstrations and fixed before the held-out suite. The success and failure
videos use a separate validation seed and do not alter published success counts.
[Protocol](../evidence/vision/benchmark/protocol.json) ·
[Per-variant and per-scenario metrics](../evidence/vision/benchmark/summary.json) ·
[All rollouts and commands](../evidence/vision/benchmark/rollouts.jsonl.gz)

## Quick Start and experiment reproduction

Use Python 3.10. The existing `roboforge demo` command still works.
For CUDA training install the matching PyTorch wheel from the official CUDA
index first. On Linux without a display, use `xvfb-run -a` for commands that
render, or EGL where supported. Windows hosted CI runs the non-rendering suite.
The full native Windows rendering suite and the Linux Xvfb CI suite cover
the RGB-D path.

```sh
python -m pip install -e ".[learning,test]"
roboforge demo --instruction "sort red then blue" --seed 4
python -m pytest -ra
```

Download the dataset and checkpoint archives from the [prerelease](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.2.0-rc1).
They contain only synthetic trajectories and locally trained policy weights.
Check the [SHA-256 values](../evidence/vision/assets-sha256.txt). For a checkpoint
smoke test, extract the archive with Python and run the exact validation recording.

```sh
python -m zipfile -e vision-checkpoints-rc1.zip runs
python -m roboforge.vision_demo runs/checkpoints/waypoint-7/best.pt runs/vision-demo --waypoint
```

From source, the commands below reproduce data collection, training and held-out
evaluation. Use an unused destination for each stage.

```sh
python -m roboforge.vision_data runs/dataset
python -m roboforge.vision_train runs/dataset runs/checkpoints --device cuda
python -m roboforge.vision_waypoint runs/dataset runs/checkpoints/waypoint-7 --device cuda
python -m roboforge.vision_eval runs/checkpoints runs/benchmark --trials 6
python -m roboforge.vision_console evidence/vision runs/vision-console.html
```

For LeRobot, use the optional `.[lerobot]` extra in a separate environment.
Use a short cache path on Windows if Arrow reaches the Windows path limit.

```sh
python -m roboforge.vision_lerobot runs/dataset runs/lerobot-validation --split validation --limit 3
```

## Advanced imitation learning scope

The implemented chunk model uses supervised multi-step regression and
receding-horizon execution. The ACT reference uses transformer-based action
chunks and temporal aggregation. Diffusion Policy learns a denoising model
over action sequences. DAgger collects expert corrections on states visited
by the learned policy, addressing the train–execution distribution mismatch.
Failed demonstrations and policy rollouts are retained, but these training
runs did not include online expert correction or implement full ACT,
Diffusion Policy or VLA training.
[ACT reference implementation](https://github.com/tonyzhaozh/act) ·
[LeRobot ACT documentation](https://huggingface.co/docs/lerobot/act) ·
[Diffusion Policy implementation](https://github.com/real-stanford/diffusion_policy) ·
[DAgger paper](https://proceedings.mlr.press/v15/ross11a.html) ·
[LeRobotDataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
