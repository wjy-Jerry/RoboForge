# 求职交付

## v0.2 视觉学习经历

| 方向 | 中文 | English |
|---|---|---|
| Robot Learning | 采集 192 条 MuJoCo Panda RGB-D 专家轨迹，保留 24 条失败轨迹，并按完整 episode 与场景切分。在 RTX 4060 上以三个训练种子对照状态 BC、直接视觉 CNN 和轻量动作分块。 | Collected 192 MuJoCo Panda RGB-D expert episodes, including 24 failures, and split by episode and scene. Trained state BC, direct vision CNNs, and lightweight action chunking on an RTX 4060 across three seeds. |
| 具身智能 / 机器人软件 | 实现带固定外部技能时序的标定 RGB-D 航点 BC，在 36 个留出仿真场景中成功 16 次。在 684 次配对运行中记录并分析端到端视觉 CNN 的零成功结果。 | Implemented calibrated RGB-D waypoint BC with fixed external skill timing and completed 16/36 held-out simulation trials. Recorded and analyzed the end-to-end CNNs' zero-success results in a 684-rollout paired benchmark. |
| AI Infra | 发布带轨迹哈希的数据版本、原始动作日志和训练权重，并验证 LeRobot v3 本地导出及 RGB-D 字段往返。 | Released hashed episode data, action logs and reproducible checkpoints, and verified local LeRobot v3 export and RGB-D value round trips. |
| AI Agent | 审计语言任务运行时的执行约束和真值接口，将视觉策略输入、外部技能调度、故障注入和成功判定独立记录。 | Audited the language-driven robot runtime and documented separate policy observations, external skill timing, scripted disturbances and success verification. |

项目结果与复现记录见 [v0.2.0-rc1](https://github.com/wjy-Jerry/RoboForge/releases/tag/v0.2.0-rc1) 和[留出评测报告](vision-learning.md)。

## v0.2 源码追问

1. **视频帧怎样与动作对齐？** 每四个控制 tick 记一次先于执行的观测，保留当前 proprioception、前一命令与将发送的专家动作。见 [vision_data.py · VisionRecorder](../roboforge/vision_data.py)。
2. **如何避免专家阶段泄漏？** 直接 CNN 输入不接收阶段；专家阶段是训练期辅助分类标签。航点对照明确保留外部时序。见 [vision_train.py · batch_loss 和 Actor](../roboforge/vision_train.py)。
3. **分块监督怎样避免跨 episode 取动作？** 以独立的结束索引掩蔽超界目标，预测四步后执行前两步。见 [vision_train.py · batch_loss](../roboforge/vision_train.py)、[vision_eval.py · vision_rollout](../roboforge/vision_eval.py)。
4. **航点路线用到了哪些真实状态？** 使用相机标定、RGB-D、机器人关节观测与任务号，动作阶段由外部固定时序执行，物体真值留给评测。见 [vision_waypoint.py · estimate_source](../roboforge/vision_waypoint.py)。
5. **低离线损失为何仍出现 0/36？** 学习控制下的接触与闭合时机改变了后续输入。两个单步 CNN 的闭合指令均仅见于 2/108 次执行，分块虽有 98/108 次闭合，仍没有完成放置。见 [视觉实验报告](vision-learning.md)。
6. **如何对齐有无恢复试验？** 同一 checkpoint、同一场景和扰动 tick 对照，只切换恢复开关。触发信号来自双指开口和闭合指令。见 [vision_eval.py · evaluate](../roboforge/vision_eval.py)。
7. **LeRobot 10 Hz 怎么保存原采样率？** 元数据记录名义 10 Hz，按原 tick 保留每一行的精确秒数，验证回读时逐项比较。见 [vision_lerobot.py · export](../roboforge/vision_lerobot.py)。
8. **如何验证离线测试场景没有进入训练？** 收集和评测分别使用独立种子范围，Archive 直接跳过 test，并通过不存在的测试文件验证这条路径。见 [test_vision.py · test_archive_never_opens_test_episode](../tests/test_vision.py)。

## 双语简历描述

| 方向 | 中文 | English |
|---|---|---|
| 具身智能 | 搭建 MuJoCo Franka Panda 操控平台，串联局部语言规划、RGB-D 定位、接触抓放和失败恢复；设计 5 类配对场景并记录 280 次运行。 | Built a MuJoCo Franka Panda platform integrating local language planning, RGB-D localization, contact-based manipulation and recovery. Evaluated seven variants across 280 paired runs. |
| 机器人软件 | 实现 7 自由度 Panda 的雅可比阻尼最小二乘 IK、关节目标限幅与插值、接触约束及技能边界状态恢复，复现双色方块接触抓放。 | Implemented Jacobian-based damped least-squares IK, rate-limited joint servos, contact monitoring and skill-boundary checkpoints for physical two-cube sorting in simulation. |
| 机器人学习 | 从 72 条物理仿真专家轨迹生成约 3 万个状态–动作对，以 episode 划分数据，在 RTX 4060 训练阶段条件 BC，并在独立 MuJoCo 种子上评测。 | Generated approximately 30,000 state–action pairs from 72 simulated expert episodes, trained stage-conditioned PyTorch behavior cloning on an RTX 4060 and evaluated the learned policy in held-out simulation rollouts. |
| AI Agent | 用本地 Qwen 对类型化动作计划进行真实推理，基于反馈重定位和重试；固定协议中 Qwen 基线从 18/40 提升到 30/40。 | Ran local Qwen inference over typed robot plans and added feedback-driven relocalization and retry, improving task completion from 18/40 to 30/40 in the fixed evaluation protocol. |
| AI Infra | 构建 SHA-256 轨迹校验、训练日志、配对评测账本和离线实验控制台，使失败案例、模型表现和训练开销可追踪。 | Built hashed episode manifests, training telemetry, paired benchmark logs and an offline replay console for reproducible robot-learning experiments. |

## 50 道源码面试题

### 物理仿真与控制

1. **场景如何装配？** 读入授权 Panda MJCF，扩展世界物体、TCP、相机和灯光，通过虚拟文件系统传入 mesh。见 [sim.py · scene_xml](../roboforge/sim.py)。
2. **为什么使用虚拟文件系统？** 避免 MuJoCo 在 Windows 非 ASCII 绝对网格路径上的编码问题，且安装包可以自带资产。见 [sim.py · scene_xml](../roboforge/sim.py)。
3. **仿真的时间尺度是什么？** 2 ms 的物理步长，12 个物理步对应 24 ms 控制周期。见 [sim.py · SUBSTEPS 和 step](../roboforge/sim.py)。
4. **FK 如何得到 TCP？** 在当前广义状态执行前向计算，读取已命名 site 的世界坐标。见 [sim.py · endpoint](../roboforge/sim.py)。
5. **IK 在优化什么？** TCP 世界坐标与固定向下姿态的误差，旋转分量使用权重 0.35。见 [sim.py · ik](../roboforge/sim.py)。
6. **阻尼有什么作用？** 在雅可比退化附近限制逆映射的放大，代价是步长和收敛速度可能下降。见 [sim.py · ik](../roboforge/sim.py)。
7. **为什么求 IK 需要 scratch state？** 迭代只在临时 MjData 修改关节姿态，线上仿真保留原关节和接触状态。见 [sim.py · PandaSim.ik](../roboforge/sim.py)。
8. **运动约束在哪几层？** IK 校验工作空间，执行器限制关节目标，插值限制命令变化，物理子步监测意外接触。见 [sim.py · ik 和 step](../roboforge/sim.py)。
9. **抓取为何属于物理接触？** 夹爪通过 tendon 伺服闭合，由接触与摩擦抬起自由体方块。见 [panda.xml · actuator](../roboforge/assets/panda/panda.xml)、[runtime.py · execute](../roboforge/runtime.py)。
10. **如何区分允许的碰撞？** 只允许夹爪指与当前目标发生机器人–物体接触，自碰撞和机器人–地面接触触发异常。见 [sim.py · _unexpected_contact](../roboforge/sim.py)。
11. **放置成功如何确认？** 依次检查平面误差、高度、平移速度，确保物体进入区域并已趋于静止。见 [sim.py · placed](../roboforge/sim.py)。
12. **随机化覆盖哪些属性？** 同一 seed 复现两种颜色的初始位置。wide 域扩大位置区间并降低随机摩擦。见 [sim.py · reset](../roboforge/sim.py)。

### 感知与智能体

13. **RGB-D 如何定位立方体？** 先做颜色掩码，以深度和焦距反投影，再保留接近顶面的点并估计中位数。见 [sim.py · rgbd_location](../roboforge/sim.py)。
14. **RGB-D 控制有哪些仿真特权？** 源物体位置由图像估计，抬升、落位和碰撞仍使用仿真引擎状态校验。见 [runtime.py · episode 和 execute](../roboforge/runtime.py)。
15. **为什么校准焦距与图像高度有关？** MuJoCo 的 fovy 是垂直视场角，因此焦距像素值取半高除以半视场角的正切。见 [sim.py · rgbd_location](../roboforge/sim.py)。
16. **完全遮挡怎么构造？** 对准相机到物体顶面射线记录的 mocap 遮挡物位置，渲染遮挡且不引入接触。见 [sim.py · occlude](../roboforge/sim.py)。
17. **规则规划接受什么语法？** 中英文正向分拣指令，支持一个或两个目标，并保持提及顺序。见 [runtime.py · rule_plan](../roboforge/runtime.py)。
18. **结构化计划怎样验证？** Plan 构造时检查非空、颜色受支持、目标无重复。见 [runtime.py · Plan](../roboforge/runtime.py)。
19. **Qwen 具体做了什么？** 从真实因果模型取最后一位 logits，在五个数字 token 的分布中决定排序或拒绝。见 [planner.py · LocalPlanner.score](../roboforge/planner.py)。
20. **模型拒绝时会怎样？** 产生可记录的拒绝，基准账本保留失败；没有规则回退。见 [planner.py · score](../roboforge/planner.py)、[benchmark.py · evaluate](../roboforge/benchmark.py)。
21. **开环与闭环变体的区别？** 初始计划相同。闭环会在技能执行失败后重新观测并执行一次重试。见 [benchmark.py · variants](../roboforge/benchmark.py)。
22. **抓取失败何时判定？** lift 阶段结束后检查物体高度，低于 75 mm 就返回 grasp_failed。见 [runtime.py · execute](../roboforge/runtime.py)。
23. **为什么恢复过程先停靠？** 把夹爪从目标一侧移开，可以减少其在俯视图对物体的遮挡。见 [runtime.py · release_and_settle](../roboforge/runtime.py)。
24. **中断恢复的粒度是什么？** 完成一个技能后持久化积分状态、任务游标、计数和历史；恢复从下一技能继续。见 [cli.py · run_demo](../roboforge/cli.py)。
25. **为什么两种干预都应留下事件？** relocation 模拟过期位置，grasp slip 模拟夹持失败；事件提供比较和重现场景的时间点。见 [runtime.py · episode 和 execute](../roboforge/runtime.py)。

### 数据与模型

26. **观测–动作怎么对齐？** 在发送本控制 tick 的命令前记录状态、qpos 和动作，图像通过 image_index 对齐。见 [data.py · Recorder](../roboforge/data.py)。
27. **训练切分怎样避免泄漏？** 轨迹以 seed 入集，切分在 episode 级完成，随后才拼接该 split 的帧。见 [data.py · collect](../roboforge/data.py)、[learning.py · tensors](../roboforge/learning.py)。
28. **数据完整性怎么验证？** 验证逐文件 SHA-256、形状、有限值、连续 tick 和图像索引。见 [data.py · validate](../roboforge/data.py)。
29. **失败轨迹是怎么处理的？** 保留轨迹、结果和失败分类。BC 的专家目标来自成功 episode。见 [data.py · collect](../roboforge/data.py)、[learning.py · train](../roboforge/learning.py)。
30. **回放与重跑有何区别？** 回放渲染记录的 qpos；重跑由相同环境配置、种子和控制器重新生成轨迹。见 [data.py · replay](../roboforge/data.py)。
31. **训练用的输入是什么？** 18 维 proprioception、3 维源位置、3 维目标位置和 8 维技能阶段，合计 32 维。见 [runtime.py · state_vector](../roboforge/runtime.py)。
32. **动作目标与损失如何定义？** 七维标准化关节目标使用 MSE，二值 gripper 使用 logits BCE。见 [learning.py · loss_of](../roboforge/learning.py)。
33. **为什么使用阶段条件？** 相同空间位置在接近、抬升和释放阶段对应不同目标，阶段减少监督目标的歧义。见 [runtime.py · PHASES](../roboforge/runtime.py)。
34. **如何保持归一化参数一致？** 参数由训练 split 估计，伴随 checkpoint 保存并在推理使用。见 [learning.py · train 和 load_policy](../roboforge/learning.py)。
35. **如何决定最佳 checkpoint？** 逐 epoch 验证，在更低验证损失时保存，最后用该 checkpoint 测试。见 [learning.py · train](../roboforge/learning.py)。
36. **BC 如何避免调用道具真值来求专家动作？** BC 从特征直接输出关节和夹爪目标。其输入仍包含被赋予的源与目标位置。见 [runtime.py · RobotSkills.execute](../roboforge/runtime.py)。
37. **显存测量的口径是什么？** 取 PyTorch 累计峰值 allocated/reserved，二者分别表示活跃分配和缓存池保留显存。见 [learning.py · train](../roboforge/learning.py)。
38. **切换到视觉 BC 需要什么？** 对齐成对 RGB-D 和控制；用编码器和视觉条件策略替换位置输入，继续在隔离的种子上闭环评测。见 [data.py · Recorder](../roboforge/data.py)、[learning.py · MLP](../roboforge/learning.py)。
39. **为何更低的 BC loss 没有带来更高成功率？** 平均帧误差对窄抓取窗口和训练分布外干预不敏感。两个数据规模在本方案里同为 24/40。见 [实测报告](results.md)。

### 评测与工程

40. **为什么做成对实验？** 各变体共享同一个种子和任务，降低场景差异干扰。见 [benchmark.py · scenarios 和 evaluate](../roboforge/benchmark.py)。
41. **如何防止错误的计划被物理成功掩盖？** 评估真实执行的计划与预先声明的任务计划是否完全一致。见 [benchmark.py · evaluate](../roboforge/benchmark.py)。
42. **40 个场景能否算 40 个独立语言样本？** 同四条指令被复用于 40 个物理评测，每条仅推理一次。独立语言样本数为四。见 [benchmark.py · learned_plans](../roboforge/benchmark.py)。
43. **评测如何处理未执行的计划？** 为拒绝建立零动作记录，任务与规划成功率仍以完整方案为分母。见 [benchmark.py · evaluate](../roboforge/benchmark.py)。
44. **Recovery Rate 的分母是什么？** 有第二次尝试的技能数，无尝试时报告空值。见 [benchmark.py · summarize](../roboforge/benchmark.py)。
45. **Collision Rate 如何定义？** 分别统计带异常接触的 episode 占比和异常控制 tick 占比。见 [benchmark.py · summarize](../roboforge/benchmark.py)。
46. **策略延迟和吞吐有何不同？** 前者计量单次动作推理，后者计量端到端 episode 每秒执行的物理步。见 [runtime.py · execute 和 episode](../roboforge/runtime.py)。
47. **当前泛化结果涵盖什么？** 未见的宽位置区间和更低随机摩擦；场景几何与对象形状保持一致。见 [sim.py · reset](../roboforge/sim.py)。
48. **快照写到一半会损坏原结果吗？** JSON 先写同目录临时文件，写完再替换目标文件。见 [data.py · write_json](../roboforge/data.py)。
49. **如何验证恢复的一致性？** 测试比较无暂停和恢复运行的完整事件顺序及最终坐标。见 [test_runtime.py · test_skill_boundary_resume](../tests/test_runtime.py)。
50. **控制台如何保证显示的是同一次实验？** 从模拟 GIF、任务跟踪、Camera 输出和 benchmark 摘要生成自包含 HTML，在界面按场景筛选已计算的数据。见 [console.py · build](../roboforge/console.py)。
