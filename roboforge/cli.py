"""Command line entry points for simulation, trajectories, learning and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from .data import Recorder, annotated, collect, replay, save_gif, validate, write_json
from .runtime import PERTURBATIONS, Plan, Sort, episode, rule_plan
from .sim import PandaSim

CHECKPOINT_SPEC = mj.mjtState.mjSTATE_INTEGRATION


def selected_plan(args):
    if args.model is None:
        return rule_plan(args.instruction), "rule"
    from .planner import LocalPlanner
    return LocalPlanner(args.model, args.model_device)(args.instruction), "local-llm"


def run_demo(args):
    if args.pause_after is not None and (args.pause_after < 1 or args.snapshot is None):
        raise ValueError("--pause-after requires a positive skill count and --snapshot")
    if args.resume and args.snapshot and args.resume.resolve() == args.snapshot.resolve():
        raise ValueError("Use a different destination for a new snapshot")
    settings = dict(seed=args.seed, domain=args.domain, perturbation=args.perturbation,
                    recovery=not args.open_loop, percept=args.perception)
    saved = None
    if args.resume:
        saved = json.loads(args.resume.read_text(encoding="utf-8"))
        if saved["schema"] != 1 or saved["mujoco"] != mj.__version__:
            raise ValueError("Snapshot requires the same schema and MuJoCo version")
        plan = Plan(tuple(Sort(item["color"]) for item in saved["plan"]))
        planner, settings = saved["planner"], saved["settings"]
    else:
        plan, planner = selected_plan(args)
    record = Recorder(args.stride, capture_demo=True) if args.output else None

    def checkpoint(sim, runtime):
        if args.snapshot is not None:
            vector = np.empty(mj.mj_stateSize(sim.model, CHECKPOINT_SPEC))
            mj.mj_getState(sim.model, sim.data, vector, CHECKPOINT_SPEC)
            write_json(args.snapshot, dict(schema=1, mujoco=mj.__version__, plan=plan.as_json(),
                      planner=planner, settings=settings, integration=vector.tolist(),
                      steps=sim.steps, collision_steps=sim.collision_steps, runtime=runtime))
        return runtime["cursor"] == args.pause_after

    with PandaSim() as sim:
        if saved is not None:
            sim.reset(settings["seed"], settings["domain"])
            mj.mj_setState(sim.model, sim.data, np.asarray(saved["integration"]), CHECKPOINT_SPEC)
            mj.mj_forward(sim.model, sim.data)
            sim.steps, sim.collision_steps = saved["steps"], saved["collision_steps"]
        result = episode(sim, plan, planner=planner, observer=record, boundary=checkpoint,
                         state=None if saved is None else saved["runtime"], **settings)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(args.output / "trace.json", result)
            frame = annotated(sim.render("demo"), f"Completed   ·   tick {sim.steps}"
                              if result.get("success") else f"Stopped   ·   tick {sim.steps}")
            frame.save(args.output / "final.png")
            Image.fromarray(sim.render()).save(args.output / "rgb.png")
            depth = sim.render(depth=True)
            mm = np.clip(depth * 1000, 0, 65535).astype(np.uint16)
            Image.fromarray(mm).save(args.output / "depth-mm.png")
            save_gif([*record.frames, frame], args.output / "demo.gif", args.stride)
            if record.rows:
                record.save(args.output / "trajectory.npz")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roboforge")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run and optionally record a physical sorting task")
    demo.add_argument("--instruction", default="sort both")
    demo.add_argument("--seed", type=int, default=4)
    demo.add_argument("--domain", choices=("nominal", "wide"), default="nominal")
    demo.add_argument("--perception", choices=("state", "rgbd"), default="state")
    demo.add_argument("--perturbation", choices=PERTURBATIONS, default="none")
    demo.add_argument("--open-loop", action="store_true")
    demo.add_argument("--model", type=Path)
    demo.add_argument("--model-device", choices=("cpu", "cuda"), default="cpu")
    demo.add_argument("--output", type=Path)
    demo.add_argument("--stride", type=int, default=6)
    demo.add_argument("--snapshot", type=Path)
    demo.add_argument("--pause-after", type=int)
    demo.add_argument("--resume", type=Path)

    recording = sub.add_parser("collect", help="Generate immutable expert episodes and manifest")
    recording.add_argument("dataset", type=Path)
    recording.add_argument("--count", type=int, default=72)
    recording.add_argument("--seed-base", type=int, default=0)
    recording.add_argument("--domain", choices=("nominal", "wide"), default="nominal")
    recording.add_argument("--image-stride", type=int, default=0)
    recording.add_argument("--include-fault", action="store_true")
    quality = sub.add_parser("validate", help="Verify manifest, episode integrity and stream alignment")
    quality.add_argument("dataset", type=Path)
    playback = sub.add_parser("replay", help="Render an episode trajectory to GIF")
    playback.add_argument("trajectory", type=Path)
    playback.add_argument("gif", type=Path)
    playback.add_argument("--stride", type=int, default=8)

    fitting = sub.add_parser("train", help="Train a real PyTorch behavior cloning policy")
    fitting.add_argument("dataset", type=Path)
    fitting.add_argument("output", type=Path)
    fitting.add_argument("--epochs", type=int, default=45)
    fitting.add_argument("--limit", type=int)
    fitting.add_argument("--seed", type=int, default=7)
    fitting.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    plotting = sub.add_parser("plot", help="Plot one or more training logs")
    plotting.add_argument("plot", type=Path)
    plotting.add_argument("logs", type=Path, nargs="+")

    benchmark = sub.add_parser("benchmark", help="Evaluate paired held-out scenario seeds")
    benchmark.add_argument("output", type=Path)
    benchmark.add_argument("--trials", type=int, default=8)
    benchmark.add_argument("--model", type=Path)
    benchmark.add_argument("--model-id")
    benchmark.add_argument("--model-device", choices=("cpu", "cuda"), default="cpu")
    benchmark.add_argument("--checkpoint", type=Path, action="append", default=[])
    benchmark.add_argument("--policy-device", choices=("cpu", "cuda"), default="cpu")
    console = sub.add_parser("console", help="Render an offline experiment console from run artifacts")
    console.add_argument("demo", type=Path)
    console.add_argument("benchmark_summary", type=Path)
    console.add_argument("training_curve", type=Path)
    console.add_argument("output", type=Path)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "demo":
        if args.stride < 1:
            raise ValueError("Demo stride must be positive")
        result = run_demo(args)
        print(json.dumps(result, ensure_ascii=True))
        return int(not (result.get("success") or result.get("interrupted")))
    if args.command in ("collect", "validate"):
        manifest = (collect(args.dataset, args.count, image_stride=args.image_stride, domain=args.domain,
                            seed_base=args.seed_base, include_fault=args.include_fault)
                    if args.command == "collect" else validate(args.dataset))
        print(f"Validated {len(manifest['episodes'])} episodes")
    elif args.command == "replay":
        replay(args.trajectory, args.gif, args.stride)
    elif args.command == "train":
        from .learning import train
        report = train(args.dataset, args.output, epochs=args.epochs, limit=args.limit,
                       seed=args.seed, device=args.device)
        print(f"Best validation {report['best_validation']:.6f} at epoch {report['best_epoch']}")
    elif args.command == "plot":
        from .learning import plot
        plot(args.logs, args.plot)
    elif args.command == "benchmark":
        from .benchmark import evaluate
        local = None
        if args.model is not None:
            from .planner import LocalPlanner
            local = LocalPlanner(args.model, args.model_device)
        policies = {}
        if args.checkpoint:
            from .learning import load_policy
            policies = {f"bc-{path.parent.name}": load_policy(path, args.policy_device) for path in args.checkpoint}
            if len(policies) != len(args.checkpoint):
                raise ValueError("Pass checkpoints from distinct experiment directories")
        report = evaluate(args.output, trials=args.trials, local_planner=local, policies=policies,
                          model_id=args.model_id)
        for name, data in report.items():
            stats = data["overall"]
            print(f"{name}: {stats['successes']}/{stats['episodes']}")
    elif args.command == "console":
        from .console import build
        build(args.demo, args.benchmark_summary, args.training_curve, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
