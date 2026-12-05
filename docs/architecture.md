# System architecture

## v0.2 visual policy boundaries

```mermaid
flowchart LR
    S[Existing MuJoCo Panda] --> O[Synchronized RGB depth and proprioception]
    E[Privileged expert IK] --> A[Aligned expert joint and gripper commands]
    O --> D[Versioned complete episodes and scene profiles]
    A --> D
    D --> T[PyTorch training with train and validation episodes only]
    O --> P[Direct CNN or lightweight action chunk predictor]
    I[Task lane and previous robot command] --> P
    O --> W[Calibrated RGB-D and learned waypoint sequence]
    I --> W
    T -. checkpoints .-> P
    T -. checkpoints .-> W
    W --> Q[External waypoint timing]
    P --> C[Existing constrained joint servo]
    Q --> C
    C --> S
    S --> V[Post-rollout success verifier using simulator truth]
    V --> B[Raw held-out benchmark and offline console]
```

The direct CNN receives images, 18 proprioceptive values, its previous servo
command and a two-way task code. The auxiliary expert-stage target appears
only in the training loss. Models emit one target or four targets, with the
chunk policy consuming the first two before observing again. The waypoint
baseline uses calibrated geometry and emits eight targets for an external
schedule. See the [input and evaluation audit](vision-learning.md).

## v0.1 runtime

```mermaid
flowchart LR
    U[Language instruction] --> P[Rule parser or local Qwen]
    P --> V[Typed sort plan]
    V --> R[Runtime and retry]
    S[MuJoCo Panda scene] --> O[State or RGB-D localization]
    O --> R
    R --> K[Skill phases and constraints]
    K --> C[Expert IK or learned joint target]
    C --> S
    S --> F[Grasp placement and contact checks]
    F --> R
    K --> D[Episode recorder]
    D --> T[Split and validation]
    T --> L[PyTorch behavior cloning]
    L --> C
    R --> E[Paired held-out benchmark]
    E --> H[Offline experiment console]
    D --> H
```

## Design decisions

- **Physics ownership.** `sim.PandaSim` owns MuJoCo state and one lazily initialized
  renderer. It compiles the original Menagerie mesh blobs through a virtual
  filesystem. This handles Windows project directories containing Chinese characters.
- **Physical manipulation.** The Panda fingers move through MuJoCo actuators. Contact
  and friction carry the cube. The scenario harness can reposition an object to
  inject a failure. The normal skills never set object poses.
- **Control contract.** The action contains seven joint position targets in radians
  and a position-servo command for the tendon-driven gripper. The servo clamps
  targets to limits, rate limits arm target changes and interpolates over twelve
  2 ms physics steps. The expert uses a six-dimensional damped least-squares
  Jacobian solve on a scratch state with a downward end-effector orientation.
- **Workspace and contacts.** The expert validates TCP bounds before solving.
  The runtime stops a skill on flagged contact with the floor, another robot
  link, a non-target cube, or a target touched by a non-finger link. This is
  execution monitoring with waypoint bounds. There is no full swept-volume planner.
- **Perception.** The overhead camera provides RGB and metric depth. Color masks,
  pinhole backprojection and top-plane filtering estimate cube position. The
  arm sometimes hides part or all of a cube. Recovery parks the hand away from
  the target lane before taking a fresh observation. The result still uses
  simulator ground truth for success and lift verification.
- **Runtime boundaries.** `Plan` validates supported, distinct color targets.
  `episode` reuses the same sort skill for each typed step. Recovery releases,
  parks, relocalizes and retries the current skill once. Checkpoints persist the
  MuJoCo integration state and cursor after each completed skill.
- **Learning boundary.** The MLP predicts the skill's seven joint targets and
  binary gripper action from proprioception, source and target pose, and a
  phase indicator. The runtime owns phase timing and evaluation. This is
  stage-conditioned behavior cloning under privileged-state inputs.
- **Data boundary.** Episode NPZ archives retain state, commanded action, physical
  pose, tick and phase. Optional RGB-D arrays reference observation rows by
  index. JSON manifests bind individual archives by SHA-256 and put whole
  seeds in one split. Failures are retained in the dataset and excluded from
  the expert target set used for training.
- **Evaluation boundary.** Scenario definitions and requested sort order are
  fixed before execution. Plan validity and correctness, physical outcomes,
  episode collisions and skill attempts are recorded individually. Amplifying
  the number of physics seeds does not increase the language sample count.
