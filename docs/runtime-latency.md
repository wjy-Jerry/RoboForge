# RoboForge control latency experiment

This experiment starts from `9dd134b` on `experiment/runtime-latency`. It uses the frozen FP32 waypoint-7 artifact, 24 ms servo period, MuJoCo actuator/contact checks, Jazzy interface and independent placement verifier. The control and action executors still serialize their state updates. The experiment moves OpenGL rendering into one dedicated thread. ONNX operators and ROS QoS stay at their baseline settings.

## Profiling and selection

The four-case [development protocol](../evidence/runtime-latency/dev-protocol.json) uses new seeds and validation/training-profile scene configurations. It does not intersect the 36 frozen holdout seeds. On the development run with Fast DDS and MCAP, inline RGB-D render P95 was 25.76 ms, bridge physics step P95 was 3.34 ms, and command receive-to-callback P95 was 23.39 ms using the RMW receive stamp. Feedback source-to-policy-callback P95 was 0.47 ms. Turning MCAP off left inline jitter P95 at about 24 ms. Inline rendering runs in the bridge executor, where it delays otherwise-ready command callbacks and can consume the next 24 ms slot.

With the render worker, development jitter P95 was 0.30 ms with Fast DDS and MCAP, 0.32 ms with Fast DDS and no recorder, and 0.35 ms with Cyclone DDS and MCAP. Each worker configuration placed 3/4 cases and had zero watchdogs. This is directional evidence from a small development set. The [frozen selection](../evidence/runtime-latency/frozen-config.json) retains Fast DDS and recording. The trace indicated camera blocking, so the final branch keeps single-threaded control callbacks and does not change executor topology or callback group assignment.

## Frozen holdout results

The same-host, sequential Fast DDS A/B ran 36 cases per arm with MCAP enabled and with the same model, task order, period and scoring. Both arms used the trace build at `f516bbc`. The baseline ran first.

| Metric | Inline camera | Worker camera |
| --- | ---: | ---: |
| Absolute control jitter P50 / P95 / P99 | 0.113 / 23.730 / 24.025 ms | 0.113 / 1.620 / 1.850 ms |
| Scheduled deadline misses | 1,292 / 7,924 (16.30%) | 430 / 6,943 (6.19%) |
| Unscheduled watchdogs | 2 | 4 |
| Successful placement | 17/36 | 14/36 |
| Bridge mean CPU / max end RSS | 34.10% / 1,027.5 MiB | 37.56% / 1,077.2 MiB |

Three watchdog cases in the worker run, `51003`, `52003` and `53005`, were successful in the offline ONNX reference. The fourth, `56001`, was already a placement failure offline. All four coincided with ROS callback pauses near reported 2.5 s realtime rollbacks. There were still approximately 300 independent heartbeat wake-ups in each terminal trace window and the worker run's maximum heartbeat interval was 11.95 ms. The trace establishes a wall-clock discontinuity and a ROS dispatch gap in the same windows. It does not isolate the WSL host, RMW wait, or underlying scheduler mechanism. The recorded holdout achieved the jitter target and reduced missed slots, while safety still latched and task success declined in the observed A/B.

## Snapshot and command safety

- At every fourth physics tick, the bridge captures the sim integration state into one bounded slot and associates the episode, tick, calibration and ROS/steady capture stamps. The GL thread owns its renderer and `MjData`, restores that snapshot, runs `mj_forward`, and renders RGB and depth from the same state. The shared `MjModel` remains read-only during rendering, and the bridge drains a pending old frame before resetting scene parameters. [MuJoCo threading model](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)
- The render worker signals a guard condition. The bridge executor publishes finished images and discards results from stopped episodes. A busy camera slot skips that sample rather than queueing stale images. Camera timestamps reflect capture time, so time spent in rendering still counts toward freshness.
- The 120 ms command TTL, 250 ms simulator watchdog and 350 ms sensor watchdog are unchanged. Action cancellation, joint bounds, contact checks, episode and tick validation, and hold behavior run on the original control path. A normal ROS launch selects the worker. Set `camera_execution:=inline` to replay the baseline architecture.

## Trace schema and metrics

Each CSV has six columns without a header, `monotonic_ns,event,episode,tick,a,b`. There are separate producers for the bridge, C++ policy, camera worker and a standalone host heartbeat. The baseline and worker use the same opt-in instrumentation. Trace files are buffered on the Linux filesystem during measurement. The analyzer saves aggregated spans, a preceding event and the last three seconds of cross-process events for each watchdog. MCAP retains the original topics. A killed process can leave a torn or unwritten tail. Restart uses a separate trace file, malformed rows are counted, and the live bridge and bag retain the available command and watchdog events.

| Event | Extra fields |
| --- | --- |
| Bridge and policy `timer` | Scheduled and RCL call time. On the installed rclpy version the scheduled slot is reconstructed from time until the next timer trigger. C++ receives both values through `TimerInfo`. |
| Bridge `command_rx` | Message source monotonic stamp and hold bit. |
| Bridge `command_rx_clock` | RMW receive timestamp and sampled callback realtime. RMW-to-callback ages use these same-domain values, and the source-to-RMW estimate subtracts the receive/callback component from the end-to-end sample. This estimate is sensitive to wall-clock correction and DDS timestamp semantics. |
| C++ `frame_rx` and `feedback_rx` | Source monotonic stamp and raw RMW receive timestamp when supplied. |
| Bridge `step_begin` | Command source timestamp and reconstructed timer release. |
| Host `heartbeat` | Intended wake-up and realtime sample. A long gap in an independent process is evidence of common host scheduling/wake-up delay, without attributing it specifically to the hypervisor. |
| Policy `stop_*` | Last matching state and frame monotonic timestamps. Bridge `stop_*` marks its latch. |

Control-period absolute jitter is `|interval - 24 ms|` between applied steps. Deadline miss rate counts scheduled 24 ms slots between the first applied step's timer release and the terminal latch. A slot only meets its deadline if its own physics step completes within the slot. This includes skipped/coalesced timer releases. Episodes with no applied step are visible in the task and safety counts, with no active slots in the denominator. RSS is the maximum observed episode-end sample, and CPU is relative to one logical core. Report long host gaps and watchdogs alongside the jitter percentiles because a terminal stall can occur after the final measured interval.

The WSL environment had neither a `perf` nor an `lttng` command on PATH, and system tracing was root-only. The experiment used the shared monotonic clock with application events and raw RMW receive stamps. The single standalone heartbeat process is a liveness probe. It cannot measure every OS scheduling decision. The validation scope is WSL2 simulation with soft deadlines.

## Reproduce

Use the locked Jazzy/ONNX setup and exported model from the [runtime guide](runtime3.md). With the ROS overlay sourced and while the working directory is the repository root, use two fresh output directories. Run the workloads sequentially on the same idle host.

```bash
bash robotics_runtime/scripts/latency.sh dev "$rf_home/run/waypoint.onnx" "$rf_home/latency-dev"
bash robotics_runtime/scripts/latency.sh holdout "$rf_home/run/waypoint.onnx" "$rf_home/latency-final"
```

The holdout command verifies the model and protocol hashes. It runs 36 baseline and 36 worker evaluations with recording enabled, then the eight worker safety and recovery scenarios. The development command includes a Cyclone DDS run, using the RMW already in the pinned RoboStack environment. To draw the comparison, install Matplotlib into the reporting environment and run `python -m roboforge.plot_runtime_latency "$rf_home/latency-final"`. Unit regression covers release-slot accounting and exact RGB/depth equivalence for a real simulated snapshot while physics advances.
