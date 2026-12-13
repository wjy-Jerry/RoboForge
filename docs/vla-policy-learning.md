# RoboForge 标准策略复现

本实验从 `0dfa9f4953e3bb9659075f4d352d7f6ab02a9a22` 开始，沿用 `v0.2.0-rc1` 的 Franka Panda、相机、接触保护、放置判定与在线留出场景。业务层用薄适配器对接 LeRobot 0.4.4。RoboForge 仍使用 MuJoCo 3.3.7。

## 可复现环境

在 Ubuntu WSL2 启用 CUDA，使用 Python 3.12、PyTorch 2.9.1+cu128 与 torchvision 0.24.1+cu128。Linux 需要 `xvfb-run` 和可运行的 Mesa/GLFW。若系统 Python 没有 `Python.h`，在准备环境时安装对应开发头文件，或把 Ubuntu `libpython3.12-dev` 包提取到临时目录，通过 `CFLAGS` 加入其中的 `usr/include` 与 `usr/include/python3.12`。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
python -m pip install -e '.[learning,test]' 'lerobot[libero,smolvla]==0.4.4'
python -m pip check
```

用发布页的清单验证 `vision-dataset-v1.zip` 和 `vision-checkpoints-rc1.zip`，然后分别将两个压缩包解压到 `inputs`。以下命令应从仓库根目录运行。建议使用独立输出路径保留重试和失败证据。[RoboForge v0.2.0-rc1](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.2.0-rc1) · [LeRobot v0.4.4](https://github.com/huggingface/lerobot/releases/tag/v0.4.4)

```bash
mkdir -p runs/vla/data runs/vla/training runs/vla/evaluation
python experiments/vla/audit_release.py inputs/dataset evidence/vision/benchmark runs/vla/audit.json
for split in train validation test; do
    python -m roboforge.vision_lerobot inputs/dataset "runs/vla/data/$split" --split "$split" --act
done
python -m roboforge.vision_lerobot inputs/dataset runs/vla/data/train-success --split train --act --success-only
for seed in 7 17 27; do
    bash experiments/vla/train_act.sh runs/vla/data/train-success "runs/vla/training/act-$seed" "$seed" 1000 \
        > "runs/vla/act-$seed.log" 2>&1
done
python experiments/vla/fit_state.py inputs/dataset runs/vla/training
```

训练使用 LeRobot 的 ACT、数据集加载器、优化器、归一化和序列 padding。固定配置预测 10 步，采用 ResNet18 与宽度 128 的 Transformer，比较执行 1 步和 10 步后再获取新观测。两组使用同一 checkpoint。10 步执行在每个 chunk 内开环，两个 chunk 之间保留闭环。在线时间基准为每个 action 持有 4 个 24 ms servo tick。训练每步对应原始数据的 96 ms，LeRobot 以名义 10 Hz 索引同一帧序列。

```bash
export MUJOCO_GL=glfw
protocol=evidence/vision/benchmark/protocol.json
xvfb-run -a python experiments/vla/eval_roboforge.py "$protocol" runs/vla/evaluation/expert --policy expert
for seed in 7 17 27; do
    xvfb-run -a python experiments/vla/eval_roboforge.py "$protocol" "runs/vla/evaluation/state-$seed" \
        --policy state --checkpoint "runs/vla/training/state-matched-$seed/best.pt"
    checkpoint="runs/vla/training/act-$seed/checkpoints/last/pretrained_model"
    for steps in 1 10; do
        xvfb-run -a python experiments/vla/eval_roboforge.py "$protocol" "runs/vla/evaluation/act-$seed-k$steps" \
            --policy act --checkpoint "$checkpoint" --device cuda --execution-steps "$steps" --demo
    done
done
xvfb-run -a python experiments/vla/eval_roboforge.py "$protocol" runs/vla/evaluation/waypoint \
    --policy waypoint --checkpoint inputs/checkpoints/waypoint-7/best.pt
```

同一批成功示范用于三种学习策略。状态基线带有特权目标与外部阶段，waypoint 带有标定、深度与固定阶段时序，ACT 使用 RGB、本体状态、上一条命令与任务 lane。三个策略共享最终动作协议、MuJoCo 控制器、场景、扰动计划和成功判据。各策略观测与执行先验的差异应随结果报告。历史 RGB/RGB-D 与数据量对照可以提供背景，精确拆解相机视角与遮挡需要配对场景。

## ROS2 Runtime 调用契约

在生命周期节点初始化时加载 `roboforge.vision_act.ACTActor(checkpoint, device="cuda", execution_steps=1)` 一次。每个任务开始调用 `reset()`。每次重规划调用 `predict_action_chunk(rgb, proprio, previous_command, task)`。

| 字段 | 顺序和编码 |
|---|---|
| `rgb` | `uint8[64,80,3]`，RGB/HWC，训练相机的视角和裁剪 |
| `proprio` | `[q0…q8, dq0…dq8]`，7 个带关节顺序的旋转自由度、两指位置及对应速度 |
| `previous_command` | `[q_target0…q_target6, grip]`，上一个送入控制器并生效的目标 |
| `task` | `0` 正 y lane，`1` 负 y lane |
| 返回 | `float32[10,8]`，前 7 维为关节位置目标，最后一维为 `0`（闭合）或 `255`（张开），阈值为 `127.5` |

ROS2 进程可用同步后的 `sensor_msgs/Image` 与 `sensor_msgs/JointState` 构造输入，并将最新 chunk 交给现有控制器。关节安全限位、控制 watchdog 和实物夹爪单位转换由宿主控制器负责。仿真评测在每次控制步沿用 `PandaSim.step` 的限位和接触检查。实物驱动映射需要在目标 Runtime 中验证。

## LIBERO 固定子集

下载 Hugging Face `lerobot/smolvla_libero` revision `1611e7bf8e0769ca05e39c7604fdee32a96dd82d` 的权重、配置和 processor 文件。使用官方 `lerobot_eval` 流程，固定 `libero_spatial` 任务 `0,1`，每个任务 2 个 episode，一次一个环境，评测 seed 1000。两视角以模型 processor 的名称映射接入，使用相对末端控制。模型的 8D 本体状态、7D 末端动作、输入相机及标定与 RoboForge 的 Panda 协议不同，此 checkpoint 的成绩归入 LIBERO 子集。[SmolVLA checkpoint](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d) · [LeRobot 0.4.4 LIBERO 评测入口](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/scripts/lerobot_eval.py)

将模型文件和 `HF_HOME` 放在 WSL 的 Linux 文件系统。此工作使用 `hf-libero==0.1.6`、`robosuite==1.4.0`、GLX/Xvfb 软件显示和 CUDA 策略推理。缓存对应的 VLM revision 为 `4cde9d208e19519c36917aa170fffc7e381aa0ad`，`lerobot/libero-assets` revision 为 `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`。在 WSL 中显式选择 `glx`，避免 robosuite 1.4.0 将默认渲染模式切换到 EGL。 [robosuite 渲染入口](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/utils/binding_utils.py)

```bash
bash experiments/vla/eval_libero.sh inputs/smolvla_libero runs/vla/evaluation/smolvla-libero-fixed 2
```
