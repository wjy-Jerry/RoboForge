"""Build a portable experiment console from actual RoboForge run artifacts."""

from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence


def _url(media: bytes, kind: str) -> str:
    return f"data:image/{kind};base64,{b64encode(media).decode('ascii')}"


def build(demo: Path, benchmark: Path, curve: Path, output: Path) -> None:
    trace = json.loads((demo / "trace.json").read_text(encoding="utf-8"))
    results = json.loads(benchmark.read_text(encoding="utf-8"))
    frames = []
    with Image.open(demo / "demo.gif") as animation:
        for frame in ImageSequence.Iterator(animation):
            buffer = BytesIO()
            frame.convert("RGB").save(buffer, format="JPEG", quality=78)
            frames.append(_url(buffer.getvalue(), "jpeg"))
        stride = round(animation.info["duration"] / 24)
    with Image.open(demo / "depth-mm.png") as encoded_depth:
        depth = np.asarray(encoded_depth).astype(float) / 1000
        shade = np.uint8(np.clip((1.02 - depth) / 0.72, 0, 1) * 255)
        buffer = BytesIO()
        Image.fromarray(shade).save(buffer, format="PNG")
        depth_url = _url(buffer.getvalue(), "png")
    payload = dict(trace=trace, results=results, frames=frames, stride=stride, depth=depth_url,
                   rgb=_url((demo / "rgb.png").read_bytes(), "png"), curve=_url(curve.read_bytes(), "png"))
    content = TEMPLATE.replace("__RUN_DATA__", json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")


TEMPLATE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoboForge Experiment Console</title>
<style>
:root{color-scheme:dark;--bg:#11151c;--panel:#1b232e;--line:#344152;--text:#edf3fa;--muted:#a9b9c9;--accent:#72d5be}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:30px clamp(16px,4vw,52px)}
header{border-bottom:1px solid var(--line);margin-bottom:24px;padding-bottom:12px}
h1,h2,h3,p{margin:0 0 10px} h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.035em}
h2{font-size:21px} h3{font-size:15px} .muted,figcaption{color:var(--muted)}
.grid{display:grid;grid-template-columns:1.4fr 1fr;gap:18px;margin-bottom:18px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.frame{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#0b1016;border-radius:8px}
.controls{display:flex;gap:10px;align-items:center;margin-top:12px}
button,select{font:inherit;background:#243244;color:inherit;border:1px solid #587387;border-radius:7px;padding:6px 10px}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent)}
input[type=range]{flex:1;accent-color:var(--accent);min-width:40px} output{font-variant-numeric:tabular-nums}
figure{margin:0}.views{display:grid;grid-template-columns:1fr 1fr;gap:8px}.views img{width:100%;border-radius:6px}
ul{padding-left:18px;margin:7px 0 18px}.success{color:var(--accent)} .failure{color:#ffadaa}
table{border-collapse:collapse;width:100%;font-size:14px} td,th{border-bottom:1px solid var(--line);padding:7px;text-align:left}
table td:not(:first-child){font-variant-numeric:tabular-nums}
.table-wrap{overflow-x:auto}.curve{width:100%;border-radius:7px}
@media(max-width:800px){.grid{grid-template-columns:1fr} main{padding-top:20px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style>
<main>
<header><h1>RoboForge</h1><p class="muted">Experiment console · Franka Panda simulation</p></header>
<div class="grid">
<section class="panel"><h2>Trajectory replay</h2>
<img class="frame" id="frame" alt="Recorded MuJoCo simulation frame">
<div class="controls"><button id="play" type="button">Play</button><input id="seek" type="range" min="0" value="0" aria-label="Replay frame"><output id="time"></output></div>
<p id="phase" aria-live="off"></p></section>
<section class="panel"><h2>Execution trace</h2><p id="status"></p>
<h3>Plan</h3><ol id="plan"></ol>
<h3>Skill attempts</h3><ul id="skills"></ul>
<h3>Final camera observations</h3><div class="views">
<figure><img id="rgb" alt="Overhead RGB camera"><figcaption>RGB</figcaption></figure>
<figure><img id="depth" alt="Overhead depth with nearer objects brighter"><figcaption>Depth · near is bright</figcaption></figure>
</div></section></div>
<div class="grid">
<section class="panel"><h2>Held-out benchmark</h2>
<label>Scenario <select id="scenario"></select></label>
<div class="table-wrap"><table><thead><tr><th scope="col">Variant</th><th scope="col">Task</th><th scope="col">Plan</th><th scope="col">Recovery</th></tr></thead><tbody id="stats"></tbody></table></div></section>
<section class="panel"><h2>Behavior cloning</h2><img class="curve" id="curve" alt="Actual GPU training and validation loss curves for 10 and 50 expert episodes"></section>
</div></main>
<script id="run" type="application/json">__RUN_DATA__</script>
<script>
const data = JSON.parse(document.querySelector('#run').textContent);
const byId = id => document.getElementById(id);
const seek = byId('seek');
const play = byId('play');
const status = byId('status');
const trace = data.trace;
let timer = null;
const phases = trace.events.filter(event => event.kind === 'phase');
const percent = value => value === null ? '—' : (100 * value).toFixed(0) + '%';
function list(root, labels) {
  for (const label of labels) {
    const item = document.createElement('li');
    item.textContent = label;
    root.append(item);
  }
}
function frame(index) {
  seek.value = index;
  byId('frame').src = data.frames[index];
  const tick = index === data.frames.length - 1 ? trace.ticks : index * data.stride;
  byId('time').textContent = (tick * .024).toFixed(2) + ' s';
  const phase = phases.findLast(event => event.tick <= tick);
  byId('phase').textContent = tick === trace.ticks ? 'End of episode' : phase ? phase.color + ' · ' + phase.phase.replaceAll('_', ' ') : 'Initialization';
}
function pause() {
  clearInterval(timer);
  timer = null;
  play.textContent = 'Play';
}
play.onclick = () => {
  if (timer !== null) return pause();
  if (+seek.value === +seek.max) frame(0);
  play.textContent = 'Pause';
  timer = setInterval(() => {
    frame(+seek.value + 1);
    if (+seek.value === +seek.max) pause();
  }, data.stride * 24);
};
seek.oninput = () => { pause(); frame(+seek.value); };
seek.max = data.frames.length - 1;
frame(0);
status.className = trace.success ? 'success' : 'failure';
status.textContent = (trace.success ? 'Task completed' : 'Task failed') + ' · seed ' + trace.seed + ' · ' + trace.perception;
list(byId('plan'), trace.plan.map(step => 'Sort ' + step.color));
list(byId('skills'), trace.attempts.map(step => step.color + ' · attempt ' + step.attempt + ' · ' + step.reason.replaceAll('_', ' ')));
for (const id of ['rgb','depth','curve']) byId(id).src = data[id];
const scenario = byId('scenario');
for (const label of ['overall', ...Object.keys(Object.values(data.results)[0].scenarios)]) {
  const item = document.createElement('option');
  item.value = label;
  item.textContent = label === 'overall' ? 'All scenarios' : label;
  scenario.append(item);
}
function refresh() {
  byId('stats').replaceChildren();
  for (const [name, variant] of Object.entries(data.results)) {
    const values = scenario.value === 'overall' ? variant.overall : variant.scenarios[scenario.value];
    const row = document.createElement('tr');
    for (const value of [name, values.successes + '/' + values.episodes,
                         percent(values.planning_success_rate), percent(values.recovery_rate)]) {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    }
    byId('stats').append(row);
  }
}
scenario.onchange = refresh;
refresh();
</script>
</html>
"""
