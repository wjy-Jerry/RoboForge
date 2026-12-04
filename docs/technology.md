# 技术选型与可行性验证

调研日期为 2026 年 12 月 4 日。选择原生 Windows 上的 MuJoCo、MuJoCo
Menagerie Franka Panda、NumPy 和 PyTorch CUDA。当前源码只维护一个仿真后端。
使用项目自己的合成数据、可复现的脚本和本地开源模型权重。

## 硬件与运行实测

| 检查 | 观察 |
|---|---|
| Windows GPU | RTX 4060 Laptop GPU，驱动 572.83，8188 MiB |
| WSL 2 | Ubuntu Python 3.12.3 可读到同一 GPU；MuJoCo 在 EGL 下通过全部 7 个测试 |
| MuJoCo 3.3.7 | Windows 安装成功，加载 Panda，真实接触抓放，RGB 和米制深度渲染成功 |
| PyTorch 2.9.1+cu128 | 原生 Windows CUDA 张量运算成功，真实 BC 训练和验证成功 |
| PyBullet 3.2.7 | Windows Python 3.10 与 WSL Python 3.12 源码构建失败。WSL Python 3.11 使用预编译包成功运行 Panda、方块落地和 Tiny Renderer |
| Qwen2.5 | 0.5B 和 1.5B 都从官方权重加载并在 CUDA 上完成推理。固定对照使用 1.5B，保留有效指令被拒的记录 |
| 大规模模型 | OpenVLA、π0 和 Isaac Lab 的端到端实测未进入本版验收 |

WSL 同机探针在每个仿真器中执行 3,000 步。两个仿真器都让自由方块稳定落地，
提供 384×288 的彩色和深度帧。本次记录的纯步进吞吐分别约为 74,021
（MuJoCo）和 31,993（PyBullet）步每秒。前者使用一次批量 C 调用，后者从
Python 逐步调用，场景和求解器也不同。这些数字反映探针代码路径上的表现。
复现时在 WSL Python 3.11 中安装两个指定版本并运行
`MUJOCO_GL=egl python -m roboforge.simulator_probe runs/simulator-comparison.json`。
[原始 WSL 数据](../evidence/wsl-simulator-comparison.json)

正式实验的延迟、吞吐、训练时间和显存均见[实测报告](results.md)。
桌面系统的总显存与 PyTorch 分配器的峰值属于不同口径。ManiSkill、Isaac Lab、
robosuite 和 LIBERO 的结论来自上游源码或文档，未纳入本版安装运行矩阵。

## 候选框架、论文与取舍

| 候选 | 核对的上游证据 | 对 RoboForge 的决定 |
|---|---|---|
| MuJoCo | [Python API 源码和说明](https://github.com/google-deepmind/mujoco/blob/main/doc/python.rst)、[Panda 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/franka_emika_panda) | 直接使用 mj_step、mj_jacSite 和 Renderer，同一后端覆盖姿态、接触、回放和训练评测 |
| ManiSkill 3 | [训练与环境源码](https://github.com/mani-skill/ManiSkill)、[安装与平台矩阵](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)、[论文](https://arxiv.org/abs/2410.00425) | 并行 GPU 仿真是主要价值。上游平台矩阵对当前 Windows/WSL 的 GPU 仿真支持有限 |
| PyBullet | [源码](https://github.com/bulletphysics/bullet3)、[Quickstart Guide](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstartguide.pdf) | WSL 预编译包可用。MuJoCo 已完成跨平台抓放、度量深度和训练闭环，本版沿用一个后端 |
| Isaac Lab | [源码](https://github.com/isaac-sim/IsaacLab)、[Isaac Sim 环境要求](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) | 适合大量并行环境。官方 Isaac Sim 要求页的最低显存为 16 GB，高于当前设备 |
| robosuite | [环境、控制器和任务源码](https://github.com/ARISE-Initiative/robosuite)、[论文](https://arxiv.org/abs/2009.12293) | 参考任务组成、示范和控制分层，暂不引入第二套环境接口 |
| LIBERO | [评测及任务源码](https://github.com/Lifelong-Robot-Learning/LIBERO)、[论文](https://arxiv.org/abs/2306.03310) | 参考空间、物体、目标和长程的泛化维度。当前小型独立协议通过物理种子和干预进行对照 |
| LeRobot | [源码](https://github.com/huggingface/lerobot)、[Dataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) | v3 的 Parquet、视频和 episode 元数据适合规模化交换。这里先使用带哈希的 episode NPZ |
| OpenVLA | [模型、评测和微调源码](https://github.com/openvla/openvla)、[论文](https://arxiv.org/abs/2406.09246) | 7B 模型的 BF16 权重理论大小约 14 GB；量化可改变这个口径，当前未测量量化方案 |
| π0 / OpenPI | [源码与硬件说明](https://github.com/Physical-Intelligence/openpi)、[论文](https://arxiv.org/abs/2410.24164) | 流匹配动作生成用于后续研究。官方推理资源表和单卡可用显存有明显差距 |
| ACT | [实现](https://github.com/tonyzhaozh/act)、[论文](https://arxiv.org/abs/2304.13705) | 动作分块适合视觉模仿学习，推进前需要更丰富的轨迹及独立评测 |
| Diffusion Policy | [实现](https://github.com/real-stanford/diffusion_policy)、[论文](https://arxiv.org/abs/2303.04137) | 动作序列去噪适合多模态策略。本轮优先测量 MLP 的部署误差和干预失败 |

## 工业方案与岗位能力映射

- **具身智能与模型评测。** 任务规范、成功判据、失败分类、成对复现和消融实验对应
  Maven Robotics 的 Robotics Evaluation Engineer 描述。项目实测覆盖仿真评测。
  [Maven 招聘页](https://job-boards.greenhouse.io/mavenrobotics/jobs/5456483008)
- **机器人软件。** Ai2 强调仿真、模型、控制和诊断的接口。Apptronik 的操控岗位
  把示范、策略和物理部署接成链路。项目产出涵盖 Panda FK/IK、指间物理接触、
  状态机、轨迹录制和平台诊断。
  [Ai2 招聘页](https://job-boards.greenhouse.io/thealleninstitute/jobs/8357323)
  [Apptronik 招聘页](https://job-boards.greenhouse.io/apptronik/jobs/6236582004)
- **Robot Learning / VLA。** Diligent Robotics 的岗位覆盖数据集、动作表征、仿真域随机化
  和失败模式。本项目能展示 episode 级数据切分、CUDA 模仿学习及独立闭环评测。
  [Diligent Robotics 招聘页](https://job-boards.greenhouse.io/diligentrobotics/jobs/7651459003)
- **AI Agent 与基础设施。** 约束化模型输出、可恢复编排、Git 阶段提交、可追踪原始日志和可重跑的
  仿真协议，覆盖 AI 平台中常见的运行时与评测职责。公开岗位的职责会随招聘周期变化。
