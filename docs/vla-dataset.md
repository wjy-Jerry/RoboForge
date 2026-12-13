# RoboForge LeRobot Dataset v3 数据卡

数据来源为 RoboForge `v0.2.0-rc1` 的 MuJoCo 3.3.7 仿真 Franka Panda。原发布包 SHA-256 为 `9c7e230f3e754af5d04d0bc958a73f049a190a76f69df10ec137e307a456eb87`。逐 episode 核验其 NPZ SHA-256、帧序列、尺寸、有限值和切分。许可证 Apache-2.0。[原数据卡](https://github.com/wjy-Jerry/RoboForge/blob/0dfa9f4953e3bb9659075f4d352d7f6ab02a9a22/docs/vision-dataset.md)

| 本地 LeRobot 数据 ID | Episodes | 帧 | 失败示范 |
|---|---:|---:|---:|
| `roboforge/act-train` | 144 | 7,345 | 16 |
| `roboforge/act-validation` | 16 | 832 | 0 |
| `roboforge/act-test` | 32 | 1,603 | 8 |
| `roboforge/act-train-success` | 128 | 6,656 | 0 |

前三个目录组成完整数据，包含 192 个互不重复的 episode 和 9,780 帧。第四个目录由训练分区的成功示范导出，供策略拟合与归一化统计使用，与 waypoint 和重新拟合的 State MLP 匹配。原始 24 个失败示范中，意外接触 10 个，未抓取 2 个，未放置 12 个。在线基准另有 36 个独立种子，历史日志共 19 个变体和 684 条 rollout。

| LeRobot 字段 | 格式和解释 |
|---|---|
| `observation.images.learning` | 64×80 RGB，Parquet 嵌入图像，读取时为 CHW、`[0,1]` |
| `observation.depth_m` | 64×80 米制深度，数值数组，保持 `float32` |
| `observation.state` | 27D，依序为 9 个关节/指位置、9 个速度、8D 上一条命令、1D 任务 lane |
| `observation.previous_command` | 8D 上一条命令独立字段，供回读与审计 |
| `action` | 7 个绝对关节目标（rad）和 1 个夹爪命令（0/255） |
| `source_time_s` | 源 tick 乘以 0.024 秒，每帧间隔 0.096 秒 |
| `simulation_seed`、`episode_success` | 单独的审计字段 |
| `task` | 正/负 y lane 的自然语言指令 |

每个目录是可独立加载的本地 LeRobot 数据集，内部 `meta/info.json` 的 `train` 是 LeRobot writer 为单目录生成的默认范围。目录名与 `roboforge-export.json` 给出 RoboForge 的真实研究切分和完整 seed 列表。每个 episode 的首尾帧均回读校验 RGB、数值深度、动作、本体、上一条命令、任务、种子、成功标签和源时间。名义 10 FPS 用于 LeRobot 索引，对控制频率的解释使用准确的 96 ms。原始 `oracle` 与 `phase` 保留在源 NPZ 供基线读取。

RoboForge ACT 使用单视角 RGB、27D 状态与 8D 联合动作。任务 lane 为两个已知目标之间的离散条件。现有数据覆盖仿真单物体取放，光照、相机、遮挡和接触动力学范围以数据源 manifest 为准。
