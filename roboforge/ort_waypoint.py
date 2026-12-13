"""Use the native C++ policy and preprocessing inside the frozen evaluator."""
import ctypes as c
import math
import os

import numpy as np

from .vision_scene import IMAGE_SIZE


class OrtWaypointActor:
    mode = "waypoint"

    def __init__(self, model, library):
        self.library = c.CDLL(os.fspath(library))
        self.library.rf_open.argtypes = [c.c_char_p, c.c_char_p, c.c_size_t]
        self.library.rf_open.restype = c.c_void_p
        self.library.rf_close.argtypes = [c.c_void_p]
        self.library.rf_close.restype = None
        self.library.rf_predict.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                                            c.c_void_p, c.c_int, c.c_void_p, c.c_char_p, c.c_size_t]
        self.library.rf_predict.restype = c.c_int
        error = c.create_string_buffer(512)
        self.session = self.library.rf_open(os.fsencode(model), error, len(error))
        if not self.session:
            raise RuntimeError(error.value.decode())

    def propose(self, rgb, depth, proprio, task, calibration):
        if not self.session:
            raise RuntimeError("Policy session is closed")
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        proprio = np.ascontiguousarray(proprio, dtype=np.float32)
        camera = np.array([*calibration["camera_position"], *calibration["camera_quaternion"],
                           IMAGE_SIZE[0] / (2 * math.tan(math.radians(43) / 2))], dtype=np.float64)
        if (rgb.shape != (*IMAGE_SIZE, 3) or depth.shape != IMAGE_SIZE or proprio.shape != (18,)
                or camera.shape != (8,) or task not in (0, 1)):
            raise ValueError("Unexpected waypoint observation shape or task")
        output = np.empty((8, 8), dtype=np.float32)
        error = c.create_string_buffer(512)
        status = self.library.rf_predict(self.session, rgb.ctypes.data, depth.ctypes.data,
                                         camera.ctypes.data, proprio.ctypes.data, task,
                                         output.ctypes.data, error, len(error))
        if status == 1:
            raise ValueError(error.value.decode())
        if status:
            raise RuntimeError(error.value.decode())
        return output

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.rf_close(self.session)
        self.session = None
