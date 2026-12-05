# Vision demonstrations dataset card

**Version** `roboforge/vision-v1` · **Source** MuJoCo 3.3.7 · **License** Apache-2.0

The final archive contains 192 synthetic Panda episodes with 9,780 aligned
observation–action rows and 24 failed expert episodes. Collection took 94.9 s
on the reference host before quality validation. An initial 176-attempt pilot
exposed training-cylinder contact failures. The final schedule retained 16
cylinder training seeds and added rectangular-box profiles. The pilot manifest
and additional pilot cylinder episodes are retained for inspection.

| Split | Episodes | Scenario profiles |
|---|---:|---|
| Train | 144 | Fixed box, randomized box, randomized cylinder, randomized small rectangle |
| Validation | 16 | Distinct box camera and lighting |
| Test demonstrations | 32 | Held-out positions, color/shape, shifted camera/occlusion and dynamics |

The held-out online benchmark uses another 36 seeds beginning at 51000. The
training loader never opens the test episode archives. Split assignment uses
whole episodes, unique seeds and named scene profiles. Fixed training varies
positions. Randomized training also varies geometry, palette, camera calibration,
lighting and friction. Joint targets come from the existing expert. Occlusion
uses a visible non-contact screen in the held-out camera profile.

On every fourth 24 ms servo tick, the recorder captures the current frame before
applying the expert command. Each NPZ records 80×64 RGB, metric float32 depth,
nine positions and nine velocities including both fingers, the previous servo
command, the next expert action, its simulator tick, and audit-only oracle
features and stage label. Instructions, task lane, profile and actual numeric
scene settings are in the manifest, together with success, failure reason,
collisions and a SHA-256 for each archive. The validator checks structure,
finite values, stride and hashes.

LeRobot v3 export is local and uses Parquet image features and numeric metric
depth. LeRobot 0.4.4 uses a nominal 10 Hz export rate. The exact original 96 ms
sample period remains in the per-frame `source_time_s` field. The round-trip
probe checks decoded RGB, depth, proprioception, previous and expert commands,
instruction, seed, success and original time at the first and last frames.
Video encoding and Hub publication are outside this verified format path.
Local round trips covered 3 validation episodes (156 rows) and 64 training
episodes (3,302 rows), including the recorded training grasp failure. A total
of 134 boundary frames passed the value comparisons on native Windows.

[Final manifest](../evidence/vision/dataset-manifest.json) ·
[Pilot manifest](../evidence/vision/pilot-dataset-manifest.json) ·
[Validation round trip](../evidence/vision/lerobot-validation-roundtrip.json) ·
[Training round trip](../evidence/vision/lerobot-training-roundtrip.json) ·
[Downloads and hashes](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.2.0-rc1)
