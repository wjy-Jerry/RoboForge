# RoboForge 3.0 简历与源码面试

## 追加项目经历 · 控制周期性能实验

- **中文** · 为 ROS 2 Jazzy / MuJoCo Panda 建立跨进程单调时钟追踪，定位 RGB-D 渲染阻塞控制回调。用独立渲染线程和带时戳的 MuJoCo 状态快照，将同机 36 例对照的控制绝对抖动 P95 从 23.73 ms 降至 1.62 ms，Deadline Miss Rate 从 16.30% 降至 6.19%。保留原有安全阈值，复验八项故障，并追踪与 WSL2 墙钟回拨重合的 watchdog。
- **English** · Instrumented a ROS 2 Jazzy / MuJoCo Panda simulation with cross-process monotonic traces and isolated blocking RGB-D rendering using timestamped state snapshots. Reduced control-period P95 absolute jitter from 23.73 to 1.62 ms and scheduled deadline misses from 16.30% to 6.19% in a paired 36-case WSL2 evaluation. Revalidated eight fault scenarios and documented watchdog stops that coincided with wall-clock rollbacks.

面试时可补充结果边界。优化组完成 14/36，内联基线为 17/36。两组均在 WSL2 软时限仿真中验证，保留了实测负面案例。 [完整方法与结果](runtime-latency.md)

## 中文简历

**机器人软件 / 具身智能工程**

- 在 ROS 2 Jazzy 上实现 C++20 策略 Action 节点，复用 MuJoCo Franka Panda 的物理与关节伺服，接入同步 RGB-D、关节反馈和 TF。实现任务取消、推理期限、控制指令时效检查和仿真端 watchdog，使用 rosbag2/MCAP 记录故障前后的状态与控制命令。

**端侧推理 / Embedded AI**

- 将已训练的 PyTorch RGB-D waypoint 策略导出为 FP32 ONNX，并在 C++ ONNX Runtime CPU 中实现深度反投影、特征组装、模型校验和动作解码。在同一 WSL2 主机复跑 36 个独立留出任务，两个后端均成功 17/36。对已经采集的实景仿真 RGB-D 输入重复调用，端到端策略 P50/P95/P99 从 0.503/0.656/0.856 ms 降至 0.046/0.085/0.111 ms，包含预处理与推理。

## English résumé

**Robotics Software / Embodied AI**

- Built a ROS 2 Jazzy C++20 policy action server for MuJoCo Franka Panda, integrating synchronized RGB-D, joint feedback and TF. Implemented cancellation, inference deadlines, command freshness checks and a simulator-side watchdog. Recorded live sensor and command traces to rosbag2 MCAP for fault diagnosis.

**Edge Inference / Embedded AI**

- Exported a trained PyTorch RGB-D waypoint policy to FP32 ONNX and implemented calibrated preprocessing, model validation, and action decoding with C++ ONNX Runtime CPU. Matched the PyTorch baseline at 17/36 on a paired holdout suite under WSL2 and reduced policy-call P50/P95/P99 from 0.503/0.656/0.856 ms to 0.046/0.085/0.111 ms, including preprocessing and inference on captured MuJoCo RGB-D frames.

## 50 道源码面试题

### 原版仿真、数据和策略

1. `sim.py` 如何从 Menagerie 资产组合出 RoboForge 场景？TCP、物体和目标区分别在哪一层添加？
2. `PandaSim.step` 如何把 24 ms 的伺服步拆成 12 次物理子步？每次子步的控制值怎么得到？
3. `PandaSim.step` 的 actuator clipping 和 0.09 rad/tick 限幅分别约束什么？
4. `_unexpected_contact` 为什么传入本任务允许拾取的物体？哪些接触始终会失败？
5. `PandaSim.placed` 为什么同时检查位置、高度和速度？仅测最终位置会误判哪种情况？
6. `PandaSim.ik` 为什么使用 scratch `MjData`？阻尼项、更新裁剪、旋转权重各起什么作用？
7. `runtime.py` 中的八个阶段如何和 waypoint 训练目标对应？改变哪个文件会破坏协议一致性？
8. `vision_data.py` 在物理步前还是步后采样？`previous` 和 `action` 怎样避免错位？
9. `vision_lerobot.py` 为什么同时写 nominal FPS 和 `source_time_s`？96 ms 如何映射到整数 FPS？
10. 为什么 `vision_lerobot.py` 会验证首尾帧？这个检查能定位哪些时间错位或 dtype 错误？
11. `vision_scene.py` 如何用 seed 控制相机、光照、形状和摩擦？哪些因素进入真实策略计算？
12. `vision_eval.py` 怎么隔离 36 个 online holdout 与 32 个 test demonstrations？
13. `EvaluationScene.step` 如何注入第 28 tick 的搬动和第 86 tick 的滑移？
14. `vision_rollout` 如何执行 action chunk？为什么更多开合动作仍可能对应 0% 任务成功？
15. 原始 v0.1 状态 BC 的特权输入有哪些？为什么低验证损失无法推出闭环鲁棒性？

### C++ 和 ONNX 推理

16. `vision_waypoint.py` 为什么用半像素中心反投影？把主点写成 (40,32) 会产生什么偏差？
17. `policy.cpp` 如何把像素、米制深度和 MuJoCo 相机姿态变换到世界系？
18. `preprocess` 的色差、桌面高度、任务半区和点数阈值各自过滤什么？
19. C++ 为偶数个点计算中位数时怎样处理左右两个中心？这个实现的复杂度是什么？
20. 模型的五维输入分别来自哪里？为什么其中两维使用当前关节位置？
21. `export_onnx.py` 把哪部分动作解码放进 ONNX 图？预处理仍在哪一侧？
22. `Policy::Session` 怎样验证张量名称、形状和 dtype？为什么加载阶段失败优于首次控制时报错？
23. 解释 `Ort::Env`、`Ort::Session`、`Ort::Value` 和输入缓冲区的生命周期。
24. 为什么本模型选择单线程、顺序 CPU EP？在怎样的负载下这个选择会不同？
25. `c_api.cpp` 为什么把 C++ 异常变成状态码？`OrtWaypointActor` 何时释放 native session？
26. 比较定位失败、模型加载失败和推理超时。它们在哪里检测、如何返回？
27. `compare_runtime.py` 为什么交替运行两个后端，并使用相同的、已经采集的 RGB-D？
28. 单次策略调用和 rollout prediction 的 P50 为什么不同？哪一项包含启动、相机或物理计算？
29. 模型输出有微小浮点差异时，为什么要同时检查关节误差、夹爪完全一致和逐例结果？
30. RTX 4060 可见、CUDA provider 加载成功、CUDA 实际承载图节点分别如何确认？

### ROS 2、控制和故障

31. 为什么 `/prepare` 使用独立服务、`/run_policy` 使用 Action？
32. `Frame.msg` 如何让 RGB 和 depth 对齐？C++ 如何校验 stride、endianness 和帧信息？
33. `world → learning_optical` 的变换为何要相对 MuJoCo 相机绕 X 轴转 180°？
34. 为什么 feedback 和 RGB-D 使用 transient-local QoS？多目标重启时 episode ID 防止了什么？
35. `ServoCommand` 为什么同时携带 episode、tick 和单调时间戳？
36. WSL 墙钟回跳如何影响 ROS header 和 DDS bag 时间？哪些超时逻辑改用单调时钟？
37. `PandaBridge` 为什么在收到和消费命令时都检查时效？
38. 同一 tick 的命令重发如何补偿传输或回调延迟？为什么 MuJoCo 只执行一次？
39. C++ 动作限幅和仿真 bridge 的严格命令检查在何处生效？如何测试超限输入？
40. `Node::advance` 为什么在 ROS executor 之外执行 ORT？超时后怎么处理尚未结束的结果？
41. Cancel 和 goal timeout 在源码中如何触发 hold？用户通过哪些字段判断终态？
42. 策略节点退出后，为什么仿真仍能独立停止？如果仿真进程退出，哪些机制无法验证？
43. `ros_evaluate.py` 如何区分丢 RGB-D、丢控制命令和停止策略进程？
44. 为什么 Action 的 SUCCEEDED 和任务完成不能直接画等号？`Score.srv` 的 oracle 检查了什么？
45. `actuator_hold` 证明了什么？换成实际电机和制动器时还需要哪些证据？

### 评测、复现和架构取舍

46. 如何从 MCAP 中核对“最后一个新鲜反馈 → 控制命令 → 停机”的顺序？
47. 控制周期 P95 与绝对抖动 P95 的公式是什么？为什么需报告 missing periods？
48. 进程 CPU 百分比和 RSS 如何采集？为什么离线双后端 RSS 无法做单独的模型占用对照？
49. 在同一套 36 个任务上，为什么应以同机 PyTorch 复跑作基线？历史 Windows 的 54005 有什么差异？
50. 为什么这次复用原 Panda bridge 和伺服评测，怎样在不改变留出任务定义的前提下评估接入 ros2_control？
