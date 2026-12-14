"""One in-flight RGB-D snapshot and a thread-owned MuJoCo renderer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic_ns

import mujoco
import numpy as np

from .runtime_trace import Trace
from .vision_scene import CAMERA, IMAGE_SIZE


@dataclass(frozen=True)
class Capture:
    episode: int
    tick: int
    monotonic_ns: int
    stamp: object


class CameraWorker:
    """The bridge drains work before changing the shared model at episode reset."""

    def __init__(self, notify):
        self.notify = notify
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd")
        self.trace = Trace("camera")
        self.cache = {}
        self.future = None
        self.state = None
        self.geometry = None

    def submit(self, scene, capture):
        if self.future is not None:
            return False
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        if self.geometry != scene.geometry:
            self.state = np.empty(mujoco.mj_stateSize(scene.model, spec), dtype=np.float64)
            self.geometry = scene.geometry
        mujoco.mj_getState(scene.model, scene.data, self.state, spec)
        self.future = self.executor.submit(self.render, scene.geometry, scene.model, self.state, spec, capture)
        self.future.add_done_callback(lambda _: self.notify())
        return True

    def take(self, wait=False):
        if self.future is None or (not wait and not self.future.done()):
            return None
        future, self.future = self.future, None
        return future.result()

    def render(self, geometry, model, state, spec, capture):
        episode, tick = capture.episode, capture.tick
        self.trace.event("camera_job_begin", episode, tick, capture.monotonic_ns)
        if geometry not in self.cache:
            self.cache[geometry] = mujoco.MjData(model), mujoco.Renderer(
                model, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
        data, renderer = self.cache[geometry]
        self.trace.event("restore_begin", episode, tick)
        mujoco.mj_setState(model, data, state, spec)
        mujoco.mj_forward(model, data)
        self.trace.event("restore_end", episode, tick)
        self.trace.event("render_begin", episode, tick)
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=CAMERA)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=CAMERA)
        depth = renderer.render()
        self.trace.event("render_end", episode, tick)
        self.trace.event("camera_job_end", episode, tick)
        return capture, rgb, depth

    def close(self):
        def close_contexts():
            for _, renderer in self.cache.values():
                renderer.close()
            self.trace.close()

        # Finalization runs on the same thread as creation and rendering.
        self.executor.submit(close_contexts).result()
        self.executor.shutdown()
