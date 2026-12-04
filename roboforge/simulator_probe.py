"""Optional Phase 0 physics and renderer smoke probe for MuJoCo and PyBullet."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from .data import write_json
from .sim import PandaSim

STEPS = 3000


def mujoco_probe() -> dict:
    with PandaSim() as sim:
        sim.set_object("red", [0.46, 0.18, 0.20])
        start = perf_counter()
        mj.mj_step(sim.model, sim.data, nstep=STEPS)
        throughput = STEPS / (perf_counter() - start)
        mj.mj_forward(sim.model, sim.data)
        rgb, depth = sim.render(), sim.render(depth=True)
        return dict(version=mj.__version__, physics_steps_s=throughput, joints=7,
                    cube_final_height_m=float(sim.object_xyz("red")[2]),
                    rgb_shape=list(rgb.shape), depth_shape=list(depth.shape),
                    depth_finite=bool(np.isfinite(depth).all()))


def bullet_probe() -> dict:
    import pybullet as bullet
    import pybullet_data

    client = bullet.connect(bullet.DIRECT)
    try:
        bullet.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        bullet.setTimeStep(0.002, physicsClientId=client)
        bullet.setGravity(0, 0, -9.81, physicsClientId=client)
        bullet.loadURDF("plane.urdf", physicsClientId=client)
        arm = bullet.loadURDF("franka_panda/panda.urdf", useFixedBase=True, physicsClientId=client)
        cube = bullet.loadURDF("cube_small.urdf", [0.46, 0.18, 0.20], physicsClientId=client)
        arm_joints = sum(bullet.getJointInfo(arm, joint, physicsClientId=client)[2] == bullet.JOINT_REVOLUTE
                         for joint in range(bullet.getNumJoints(arm, physicsClientId=client)))
        start = perf_counter()
        for _ in range(STEPS):
            bullet.stepSimulation(physicsClientId=client)
        throughput = STEPS / (perf_counter() - start)
        height = bullet.getBasePositionAndOrientation(cube, physicsClientId=client)[0][2]
        view = bullet.computeViewMatrix([0.55, 0, 0.95], [0.55, 0, 0], [0, 1, 0])
        projection = bullet.computeProjectionMatrixFOV(44, 4 / 3, 0.05, 2.0)
        _, _, rgb, depth, _ = bullet.getCameraImage(384, 288, view, projection,
                                                    renderer=bullet.ER_TINY_RENDERER, physicsClientId=client)
        return dict(version=version("pybullet"), physics_steps_s=throughput, joints=arm_joints,
                    cube_final_height_m=height, rgb_shape=list(np.asarray(rgb).shape),
                    depth_shape=list(np.asarray(depth).shape), depth_finite=bool(np.isfinite(depth).all()))
    finally:
        bullet.disconnect(client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    options = parser.parse_args()
    write_json(options.result, dict(platform=platform.platform(), python=platform.python_version(),
               steps=STEPS, mujoco=mujoco_probe(), pybullet=bullet_probe()))
