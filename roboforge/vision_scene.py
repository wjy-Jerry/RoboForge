"""Versioned scenes for the Panda vision-learning suite."""

from dataclasses import dataclass
from functools import cache
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .sim import COLORS, HALF, PandaSim, scene_xml

IMAGE_SIZE = (64, 80)
CAMERA = "learning"
STRIDE = 4
TASKS = ("Move the positive-y object to its matching green pad.",
         "Move the negative-y object to its matching green pad.")
PALETTES = (
    ((0.85, 0.10, 0.10), (0.08, 0.28, 0.91)),
    ((0.88, 0.50, 0.06), (0.05, 0.80, 0.68)),
    ((0.59, 0.13, 0.81), (0.60, 0.76, 0.09)),
    ((0.95, 0.40, 0.66), (0.07, 0.61, 0.77)),
)


@dataclass(frozen=True)
class Profile:
    split: str
    geometry: str
    spread: float
    palette: int
    camera_shift: float = 0.0
    light: float = 0.75
    friction: float = 1.3
    partial_occlusion: bool = False
    jitter: bool = False


PROFILES = {
    "train-fixed": Profile("train", "box", 0.026, 0),
    "train-random-box": Profile("train", "box", 0.038, 1, -0.027, 0.67, 0.98, jitter=True),
    "train-random-cylinder": Profile("train", "cylinder", 0.038, 2, 0.027, 0.87, 1.14, jitter=True),
    "train-random-rectangle": Profile("train", "small-box", 0.038, 2, 0.036, 0.92, 1.18, jitter=True),
    "validation": Profile("validation", "box", 0.031, 0, 0.012, 0.79),
    "test-position": Profile("test", "box", 0.032, 0),
    "test-appearance": Profile("test", "wide-box", 0.034, 3, 0.010, 0.80),
    "test-camera": Profile("test", "box", 0.030, 0, 0.115, 0.75, partial_occlusion=True),
    "test-dynamics": Profile("test", "cylinder", 0.030, 2, 0.0, 0.45, 0.68),
}


@cache
def _learning_xml(geometry: str):
    xml, assets = scene_xml()
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    ET.SubElement(world, "camera", name=CAMERA, pos="0.91 0 0.76", fovy="43")
    for color in COLORS:
        geom = world.find(f"body[@name='{color}']/geom")
        if geometry == "cylinder":
            geom.set("type", "cylinder")
            geom.set("size", "0.019 0.019")
        elif geometry == "wide-box":
            geom.set("size", "0.024 0.016 0.019")
        elif geometry == "small-box":
            geom.set("size", "0.015 0.017 0.019")
    return ET.tostring(root, encoding="unicode"), assets


class VisionScene(PandaSim):
    """Only the harness and teachers have access to this simulator object."""

    def __init__(self, geometry: str):
        self.geometry = geometry
        super().__init__(_learning_xml(geometry), IMAGE_SIZE)

    def configure(self, name: str, seed: int, task: int) -> dict:
        profile = PROFILES[name]
        if profile.geometry != self.geometry or task not in (0, 1):
            raise ValueError("Scene geometry or task does not match")
        self.reset(seed)
        rng = np.random.default_rng(seed)
        light = profile.light * (rng.uniform(0.87, 1.13) if profile.jitter else 1)
        shift = profile.camera_shift + (rng.uniform(-0.025, 0.025) if profile.jitter else 0)
        eye = np.array([0.91, shift, 0.76])
        z = eye - np.array([0.50, 0.0, 0.06])
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        camera = self.model.camera(CAMERA)
        camera.pos[:] = eye
        mj.mju_mat2Quat(camera.quat, np.column_stack((x, y, z)).reshape(-1))
        self.model.light_diffuse[:] = light
        metadata = dict(profile=name, seed=seed, geometry=profile.geometry, camera_position=eye.tolist(),
                        camera_quaternion=camera.quat.tolist(), light=float(light), objects={})
        for color, lane, rgb in zip(COLORS, (0.15, -0.15), PALETTES[profile.palette]):
            position = [0.42 + rng.uniform(-profile.spread, profile.spread),
                        lane + rng.uniform(-profile.spread, profile.spread), HALF + 0.001]
            friction = profile.friction * (rng.uniform(0.85, 1.15) if profile.jitter else 1)
            tint = np.clip(np.array(rgb) + (rng.uniform(-0.025, 0.025, 3) if profile.jitter else 0), 0, 1)
            geom = self.model.geom(color)
            geom.friction[0] = friction
            geom.rgba[:] = [*tint, 1]
            self.set_object(color, position)
            metadata["objects"][color] = dict(xyz=position, friction=float(friction), rgb=tint.tolist())
        if profile.partial_occlusion:
            position = self.object_xyz(COLORS[task])
            point = position + (eye - position) * 0.14
            point[1] += 0.043
            self.data.mocap_pos[0] = point
            metadata["partial_occluder"] = point.tolist()
        mj.mj_step(self.model, self.data, nstep=22)
        mj.mj_forward(self.model, self.data)
        return metadata

    def sensors(self, depth: bool = True):
        rgb = self.render(CAMERA)
        metric = self.render(CAMERA, depth=True) if depth else None
        return rgb, metric, self.proprio().astype(np.float32)
