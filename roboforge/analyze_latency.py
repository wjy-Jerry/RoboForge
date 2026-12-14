"""Summarize same-host CSV traces and keep the full terminal window for watchdogs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .data import write_json

PERIOD = 24_000_000
EVENT_FIELDS = ("ns", "name", "episode", "tick", "a", "b")


def trace_path(directory, part):
    compressed = directory / (part + ".csv.gz")
    return compressed if compressed.exists() else directory / (part + ".csv")


def events(path, rejected):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        for line, fields in enumerate(csv.reader(stream), start=1):
            try:
                ns, name, episode, tick, a, b = fields
                event = int(ns), name, int(episode), int(tick), int(a), int(b)
            except ValueError:
                # A process killed during a buffered write can leave a partial row.
                rejected.append({"file": path.name, "line": line})
                continue
            yield event


def metric(values):
    return dict(n=len(values), **{
        f"p{p}_ms": float(np.percentile(values, p)) / 1e6 for p in (50, 95, 99, 100)
    }) if values else {"n": 0}


def deadline_slots(origin, stop, releases, completions):
    """Count scheduled 24 ms releases before stop, including coalesced timer slots."""
    scheduled = max(0, (stop - origin + PERIOD - 1) // PERIOD)
    completed_slots = set()
    for tick, expected in releases:
        # The rclpy call reconstructs the expected time with a second clock read.
        slot = (expected - origin + PERIOD // 2) // PERIOD
        deadline = origin + (slot + 1) * PERIOD
        if 0 <= slot < scheduled and tick in completions and completions[tick] <= deadline:
            completed_slots.add(slot)
    return scheduled, scheduled - len(completed_slots)


def analyze(run):
    rows = {row["episode"]: row for row in map(json.loads, (run / "rollouts.jsonl").read_text().splitlines())}
    if (run / "faults.json").exists():
        for entry in json.loads((run / "faults.json").read_text()).values():
            for row in (entry["fault"], *entry.get("recovery_attempts", [])):
                rows[row["episode"]] = row
    combined = defaultdict(list)
    samples = defaultdict(list)
    starts = {}
    first_feedback = {}
    first_command = set()
    source_age = {}
    frame_publish = {}
    rejected = []
    directory = run / "trace"
    for file_part in ("sim", "policy-before-restart", "policy", "camera"):
        path = trace_path(directory, file_part)
        if not path.exists():
            continue
        part = "policy" if file_part == "policy-before-restart" else file_part
        for event in events(path, rejected):
            at, name, episode, tick, a, b = event
            combined[episode].append((part, event))
            if episode not in rows:
                continue
            if name.endswith("_begin"):
                starts[part, name[:-6], episode, tick] = at
            elif name.endswith("_end"):
                began = starts.pop((part, name[:-4], episode, tick), None)
                if began is not None:
                    samples[part + "." + name[:-4]].append(at - began)
            if name == "timer" and a and b:
                samples[part + ".timer_service_lateness"].append(max(0, b - a))
                samples[part + ".timer_callback_entry"].append(max(0, at - b))
            if name in ("command_rx", "feedback_rx", "frame_rx") and a and at >= a:
                samples[name + ".source_to_callback"].append(at - a)
                if name == "feedback_rx":
                    first_feedback.setdefault((episode, tick), at)
                elif name == "command_rx":
                    source_age[episode, tick, at] = at - a
            if name == "command_rx_clock" and 0 < a <= b:
                queue = b - a
                samples["command_rx.rmw_to_callback_wall"].append(queue)
                total = source_age.get((episode, tick, at))
                if total is not None and 0 <= queue <= total:
                    samples["command_rx.source_to_rmw_estimate"].append(total - queue)
            if name == "command_pub_begin" and (episode, tick) in first_feedback:
                key = (episode, tick)
                label = "retry" if key in first_command else "first_command"
                samples["feedback_to_" + label].append(at - first_feedback[key])
                first_command.add(key)
                generated = starts.pop((part, "command_generate", episode, tick), None)
                if generated is not None:
                    samples["policy.command_generation"].append(at - generated)
            if name == "command_generate":
                starts[part, "command_generate", episode, tick] = at
            if name == "frame_publish_begin":
                frame_publish[episode, tick] = at
            if name == "frame_rx" and (episode, tick) in frame_publish:
                samples["frame_publish_to_callback"].append(max(0, at - frame_publish[episode, tick]))
            if name == "step_begin" and a and at >= a:
                samples["command_age_at_apply"].append(at - a)
            if name == "inferred":
                samples["policy.inference"].append(a)

    host = list(events(trace_path(directory, "host"), rejected))
    if not host or not combined:
        raise ValueError(f"empty host or application trace in {directory}")
    host_intervals = [(previous[0], current[0], current[5] - previous[5])
                      for previous, current in zip(host, host[1:])]
    gaps = [(a, b, w) for a, b, w in host_intervals if b-a >= 50_000_000]
    wall_steps = [{"start_ns": a, "end_ns": b, "wall_delta_ns": w, "clock_delta_ns": w - (b-a)}
                  for a, b, w in host_intervals if abs(w - (b-a)) >= 50_000_000]
    watchdogs, deadlines = [], []
    for episode, row in rows.items():
        trace = combined[episode]
        terminal = [e[0] for part, e in trace if part == "sim" and e[1].startswith("stop_")]
        steps = [e for part, e in trace if part == "sim" and e[1] == "step_begin"]
        if steps and terminal:
            origin = steps[0][5]
            stop = terminal[-1]
            finishes = {e[3]: e[0] for part, e in trace if part == "sim" and e[1] == "step_end"}
            scheduled, missed = deadline_slots(origin, stop, [(e[3], e[5]) for e in steps], finishes)
            deadlines.append(dict(episode=episode, seed=row["seed"], injected_fault=row["injected_fault"],
                                  scheduled=scheduled, missed=missed))
        reason = row["simulation"]["stop_reason"]
        if "watchdog" not in reason or not terminal:
            continue
        last = terminal[-1]
        window_start = last - 3_000_000_000
        leading = {}
        window = []
        for part, e in sorted(trace, key=lambda item: item[1][0]):
            record = dict(component=part, **dict(zip(EVENT_FIELDS, e)))
            if e[0] < window_start:
                leading[part] = record
            elif e[0] <= last + PERIOD:
                window.append(record)
        context_start = min((entry["ns"] for entry in leading.values()), default=window_start)
        watchdogs.append(dict(episode=episode, seed=row["seed"], reason=reason,
                              injected_fault=row["injected_fault"], stop_ns=last, timeline=window,
                              events_before_window=list(leading.values()),
                              host_heartbeats_since_context=sum(context_start <= e[0] <= last for e in host),
                              host_wall_steps=[entry for entry in wall_steps
                                               if context_start <= entry["end_ns"] <= last],
                              host_gaps=[{"start_ns": a, "end_ns": b, "wall_delta_ns": w}
                                         for a, b, w in gaps if a < last and b >= context_start]))
    nominal = [entry for entry in deadlines if entry["injected_fault"] == "none"]
    scheduled, misses = (sum(entry[key] for entry in nominal) for key in ("scheduled", "missed"))
    write_json(run / "trace-summary.json", dict(spans={key: metric(value) for key, value in sorted(samples.items())},
               deadline_miss_rate=misses/scheduled if scheduled else None, missed_slots=misses,
               scheduled_slots=scheduled, deadlines=deadlines,
               host_gap_count=len(gaps), host_max_gap_ms=max((b-a for a, b, _ in host_intervals), default=0)/1e6,
               host_wall_steps=wall_steps,
               rejected_trace_rows=rejected,
               nominal_watchdogs=sum(row["injected_fault"] == "none" for row in watchdogs),
               rmw_callback_clock_samples=len(samples["command_rx.rmw_to_callback_wall"])))
    write_json(run / "watchdog-timelines.json", watchdogs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        analyze(run)
