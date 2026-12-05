# Third-party assets

The Franka Emika Panda XML and meshes in `roboforge/assets/panda` come from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda).
They are supplied under the model's [Apache 2.0 license](roboforge/assets/panda/LICENSE).
RoboForge adds the TCP and scene dynamically in `roboforge/sim.py`. The upstream asset files are unmodified.

RoboForge generates its own colored cubes, targets, recordings and training data.
The vision candidate adds original synthetic scene variants and rollouts derived
from the same attributed simulator assets. The dataset and checkpoint archives
include the project's Apache 2.0 license. They contain no external datasets or
third-party model weights.
The optional Qwen model may be downloaded separately under its model license.
See the [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
