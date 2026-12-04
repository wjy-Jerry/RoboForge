# Training and evaluation report

## Data and reproducibility

The training dataset has 72 episodes from seeds 0–71. The expert completed all
72 and produced 29,952 paired observations and actions. The full comparison
uses 50 training episodes, 11 validation episodes and 11 test episodes. The
10-episode model uses the first ten training seeds with the same validation
and test sets. The benchmark seeds begin at 9100.

The separate RGB-D quality run used 16 episodes from seeds 1800–1815 and captured
an aligned 96×72 overhead image and float32 metric depth every ten control
ticks. Two injected failed grasps were retained as failed episodes. The main
training set uses state and was generated without image capture.

```sh
python -m pip install -e ".[learning,llm,test]"
roboforge collect runs/dataset --count 72
roboforge validate runs/dataset
roboforge collect runs/rgbd --count 16 --seed-base 1800 --image-stride 10 --include-fault
roboforge replay runs/dataset/episode-000004.npz runs/replay.gif
roboforge train runs/dataset runs/bc50 --epochs 45 --device cuda
roboforge train runs/dataset runs/bc10 --epochs 45 --limit 10 --device cuda
roboforge plot runs/training.png runs/bc50/training.json runs/bc10/training.json
```

The Windows reference run used Python 3.10.17, MuJoCo 3.3.7, NumPy 2.2.6,
PyTorch 2.9.1+cu128, CUDA 12.8, Transformers 4.57.6 and an RTX 4060 Laptop GPU
with 8188 MiB of reported memory. Install the CUDA build from the
[official PyTorch index](https://download.pytorch.org/whl/cu128) before the
optional project extras if the default PyTorch wheel is CPU-only. CPU is also
supported through `--device cpu`.

## Training

| Expert data | Best epoch | Validation loss | Held-out frame loss | Loop wall time | Peak allocated / reserved |
|---|---:|---:|---:|---:|---:|
| 10 episodes | 43 | 0.000968 | 0.000686 | 1.10 s | 24.68 / 46.00 MiB |
| 50 episodes | 40 | 0.000180 | 0.000166 | 5.14 s | 27.95 / 46.00 MiB |

Loss is normalized arm MSE plus gripper binary cross entropy. Statistics come
from the training split and checkpoints are selected by validation loss. Timing
covers the training loop and held-out loss, and excludes dataset loading. Memory
is measured by the PyTorch allocator and excludes driver and context overhead.
The lower held-out loss with more data left task-level rollout success unchanged
on this small benchmark. Training used seed 7, AdamW, batch size 256 and a
learning rate of 0.002.

![Training and validation loss curves](../evidence/training.png)

## Paired benchmark

Use the exact Qwen revision from the model card to reproduce the language baseline.
Its Apache-2.0 weights are downloaded separately.

```sh
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir runs/qwen
roboforge benchmark runs/benchmark --trials 8 --model runs/qwen --model-id Qwen/Qwen2.5-1.5B-Instruct --model-device cuda --checkpoint runs/bc50/best.pt --checkpoint runs/bc10/best.pt
roboforge console evidence/demo runs/benchmark/summary.json runs/training.png runs/console.html
```

Compare full scenario counts in the [README](../README.md). The
[episode-level JSONL](../evidence/benchmark/episodes.jsonl) includes all
scheduled records, including rejected plans, and the
[summary](../evidence/benchmark/summary.json) reports the metrics by variant
and scenario. Inference latency for the BC 50 model was 0.135 ms median on CPU.
The state rule run without retries averaged about 8,945 physics steps/s.
Throughput includes runtime and IK work, excludes model loading and simulator
construction, and varies with concurrent system load. There were zero flagged
collision episodes. Intentional finger–target contacts are excluded.

- **Task success** requires the expected typed plan and simulated placement of all
  requested cubes, including settling in the assigned target.
- **Planning success** requires exact order and scope. Qwen scores five choices from
  real next-token logits and rejects a supported instruction in this benchmark.
  Repeated commands reuse the initial language inference across variants and seeds.
- **Skill success** counts every first attempt and retry. **Recovery rate** is the
  fraction of retry attempts that succeed. An initial perception failure produces
  a failed skill with no recovery attempt.
- **Episode length** is the number of control ticks at 24 ms simulated time.
  **Policy latency** includes one CPU action prediction and NumPy conversion.
  **Generalization** refers to the undisrupted wide domain with unseen position
  seeds and lower randomized cube friction.
- **Open-loop planning** means no task retry. The position servos and skill
  completion checks still use feedback. **Closed-loop recovery** re-observes and
  rebuilds the failed skill's waypoints. Qwen is called for the initial plan.
- **Interventions** are reproducible harness actions. Relocate changes the cube
  pose after the source is observed and grasp slip moves the cube after closure.
  Occlusion places a visual screen in the overhead camera ray.

The separate language-only probe used eight English and Chinese commands. The
0.5B model scored 4/8 and the 1.5B model 5/8. This small exploratory sample
exposes unsupported actions, negation and ordering failures. It does not enter
the 280-run physics benchmark. Use `python -m roboforge.language_probe --help`
to run the probe on either local model.
[0.5B raw responses](../evidence/language-05b.json),
[1.5B raw responses](../evidence/language-15b.json)

## Failures and limitations

- The RGB-D runtime failed all eight fully occluded scenes and four additional
  runs involving wide-domain images. The color mask and fixed overhead camera
  expose a limited level of vision robustness.
- Both BC runs completed the nominal and wide clean cases. Both failed all
  relocation and grasp-slip cases with retries disabled. The experiment measures a
  phase-conditioned low-level policy under a known skill schedule.
- The benchmark covers two colored cubes with one geometry, one robot, one scene
  layout and four language instructions. This sample supports within-platform
  comparisons. It does not measure open-world language, unseen object geometry,
  hardware transfer or general-purpose policy performance.
- A CNN visual policy, ACT, Diffusion Policy, LeRobot export, real-robot deployment
  and VLA training were outside the validated release. The RGB-D controller
  performs geometric localization and uses privileged verification.
