"""Check schedule accounting and the asynchronous camera's real sensor contract."""
import numpy as np
import pytest

from roboforge.analyze_latency import PERIOD, deadline_slots, events
from roboforge.runtime_camera import CameraWorker, Capture
from roboforge.sim import HOME
from roboforge.vision_eval import EvaluationScene, Trial


def test_deadline_misses_include_absent_and_late_slots():
    origin = 10 * PERIOD
    releases = [(0, origin), (1, origin + 2 * PERIOD - 300), (2, origin + 3 * PERIOD)]
    completions = {0: origin + 100, 1: origin + 3 * PERIOD + 50, 2: origin + 3 * PERIOD + 200}
    assert deadline_slots(origin, origin + 3 * PERIOD + 500, releases, completions) == (4, 2)


def test_trace_retains_rows_around_torn_process_exit(tmp_path):
    path = tmp_path / "policy.csv"
    path.write_text("10,timer,1,0,7,9\n11,ste12,timer,2,0,9,10\n13,timer,2,1,10,11\n")
    rejected = []
    assert list(events(path, rejected)) == [(10, "timer", 1, 0, 7, 9), (13, "timer", 2, 1, 10, 11)]
    assert rejected == [{"file": "policy.csv", "line": 2}]


@pytest.mark.rendering
def test_render_worker_keeps_state_and_stamp_of_submitted_snapshot():
    with EvaluationScene("box") as scene:
        scene.prepare(Trial("validation", 48000, 0, "none"))
        rgb, depth, _ = scene.sensors()
        worker = CameraWorker(lambda: None)
        try:
            capture = Capture(17, scene.steps, 1234, object())
            assert worker.submit(scene, capture)
            scene.step([*HOME, 0], "red")
            assert not worker.submit(scene, Capture(17, scene.steps, 4567, object()))
            received, worker_rgb, worker_depth = worker.take(wait=True)
            assert received is capture
            np.testing.assert_array_equal(worker_rgb, rgb)
            np.testing.assert_array_equal(worker_depth, depth)
        finally:
            worker.close()
