"""Render the existing offline console pattern with vision-policy run evidence."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

from .console import TEMPLATE as LEGACY_TEMPLATE


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _image(path, media):
    return f"data:image/{media};base64," + b64encode(path.read_bytes()).decode("ascii")


def plot(training: Path, destination: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (single, waypoint) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = {"state": "#1c5970", "rgb": "#b35429", "rgbd": "#6245a9", "chunk": "#297f58"}
    for mode, color in colors.items():
        for seed in (7, 17, 27):
            history = _json(training / f"{mode}-{seed}" / "training.json")["history"]
            single.semilogy([row["epoch"] for row in history], [row["validation"] for row in history],
                           color=color, alpha=0.70, label=mode if seed == 7 else None)
    history = _json(training / "waypoint-7" / "training.json")["history"]
    for label, line in (("train", "--"), ("validation", "-")):
        waypoint.semilogy([row["epoch"] for row in history], [row[label] for row in history], line, label=label)
    single.set_title("State and direct image policies")
    waypoint.set_title("Calibrated RGB-D waypoints")
    for axes in (single, waypoint):
        axes.set(xlabel="Epoch", ylabel="Normalized imitation loss")
        axes.grid(alpha=.2)
        axes.legend()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def build(success: Path, failure: Path, summary: Path, curve: Path, output: Path):
    demos = {name: dict(gif=_image(folder / "demo.gif", "gif"), trace=_json(folder / "trace.json"))
             for name, folder in (("Waypoint placement", success), ("Direct CNN failure", failure))}
    data = json.dumps(dict(demos=demos, stats=_json(summary), curve=_image(curve, "png")),
                      ensure_ascii=True).replace("<", "\\u003c")
    style = LEGACY_TEMPLATE.partition("<style>")[2].partition("</style>")[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace("__STYLE__", style).replace("__DATA__", data), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboForge Vision Policy Evaluation</title>
<style>__STYLE__
.preview{width:100%;border-radius:8px;margin-top:10px}.metric{white-space:nowrap}
.trace-controls{display:flex;gap:12px;align-items:center;margin-top:12px}
#action{font-variant-numeric:tabular-nums;overflow-wrap:anywhere} h3{margin-top:14px}
</style>
<main>
<header><h1>RoboForge vision policies</h1><p class="muted">Franka Panda · held-out simulation and rollout recordings</p></header>
<div class="grid">
<section class="panel"><h2>Rollout recording</h2>
<label>Recording <select id="demo"></select></label>
<img class="preview" id="animation" alt="Recorded simulated Panda, RGB camera and depth camera">
<p id="outcome"></p></section>
<section class="panel"><h2>Recorded actions</h2><p id="condition"></p>
<div class="trace-controls"><label for="tick">Decision</label><input id="tick" type="range" min="0" value="0"></div>
<p id="action"></p><h3>Validation curves</h3><img class="curve" id="curve" alt="Measured normalized imitation loss"></section>
</div>
<section class="panel"><h2>Paired benchmark</h2>
<label>Scenario <select id="scenario"></select></label>
<div class="table-wrap"><table><thead><tr><th>Policy</th><th>Task</th><th>Collision</th><th>Recovery</th><th>Inference p50</th></tr></thead>
<tbody id="rows"></tbody></table></div>
</section></main>
<script type="application/json" id="payload">__DATA__</script>
<script>
const get = id => document.getElementById(id);
const report = JSON.parse(get('payload').textContent);
function options(node, values) {
  for (const value of values) {
    const choice = document.createElement('option');
    choice.textContent = value;
    node.append(choice);
  }
}
function inspect() {
  const frame = report.demos[get('demo').value].trace.frames[+get('tick').value];
  get('action').textContent = frame.result ? 'Tick ' + frame.tick + ' · ' + frame.result.replaceAll('_',' ') :
    'Tick ' + frame.tick + ' · ' + frame.gripper + ' · ' + frame.joint_target.map(x => x.toFixed(3)).join(', ') + ' rad';
}
function selectDemo() {
  const item = report.demos[get('demo').value];
  get('animation').src = item.gif;
  get('outcome').textContent = (item.trace.success ? 'Completed' : 'Failed') + ' · ' + item.trace.reason.replaceAll('_', ' ');
  get('outcome').className = item.trace.success ? 'success' : 'failure';
  get('condition').textContent = item.trace.instruction + ' Seed ' + item.trace.seed + '.';
  get('tick').max = item.trace.frames.length - 1;
  get('tick').value = 0;
  inspect();
}
function refresh() {
  get('rows').replaceChildren();
  const subset = get('scenario').value;
  for (const [name,value] of Object.entries(report.stats)) {
    const m = subset === 'All cases' ? value.all : value.scenarios[subset];
    const row = document.createElement('tr');
    for (const label of [name,m.successes + '/' + m.n,(m.collision_rate*100).toFixed(0) + '%',
      m.recovery_count ? m.recovery_successes + '/' + m.recovery_count : '—',
      m.latency_p50_ms === null ? '—' : m.latency_p50_ms.toFixed(2) + ' ms']) {
      const cell = document.createElement('td');
      cell.textContent = label;
      row.append(cell);
    }
    get('rows').append(row);
  }
}
options(get('demo'), Object.keys(report.demos));
options(get('scenario'), ['All cases', ...Object.keys(Object.values(report.stats)[0].scenarios)]);
get('demo').onchange = selectDemo;
get('tick').oninput = inspect;
get('scenario').onchange = refresh;
get('curve').src = report.curve;
selectDemo();
refresh();
</script></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, help="Evidence directory with training, benchmark and demo subdirectories")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.report / "training", args.report / "training.png")
    build(args.report / "demo-success", args.report / "demo-failure", args.report / "benchmark" / "summary.json",
          args.report / "training.png", args.output)
