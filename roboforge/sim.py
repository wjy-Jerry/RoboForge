"""MuJoCo scene, Panda kinematics and position servo interface."""

from __future__ import annotations

from functools import cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

PANDA = Path(__file__).parent / "assets" / "panda"
COLORS = ("red", "blue")
RGBA = ("0.85 0.10 0.10 1", "0.08 0.28 0.91 1")
GOALS = np.array([[0.61, 0.145, 0.019], [0.61, -0.145, 0.019]])
HOME = np.array([0, -0.15, 0, -2.1, 0, 1.95, 0.785398])
HALF = 0.019
SUBSTEPS = 12
WIDTH, HEIGHT = 384, 288


@cache
def scene_xml() -> tuple[str, dict[str, bytes]]:
    root = ET.parse(PANDA / "panda.xml").getroot()
    root.find("compiler").attrib.pop("meshdir")
    root.remove(root.find("keyframe"))
    root.find("option").set("timestep", "0.002")
    hand = root.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="tcp", pos="0 0 0.103", size="0.003", rgba="0 0 0 0")
    world = root.find("worldbody")
    props = ET.fromstring("""
      <worldbody>
        <geom name="floor" type="plane" size="1 1 0.1" rgba="0.25 0.28 0.31 1"/>
        <light pos="0.4 0 1.6" dir="0 0 -1" diffuse="0.75 0.75 0.75" castshadow="false"/>
        <camera name="overhead" pos="0.52 0 0.95" quat="1 0 0 0" fovy="44"/>
        <camera name="demo" pos="1.25 -0.90 0.88" xyaxes="0.727 0.686 0 -0.303 0.321 0.896" fovy="42"/>
        <body name="occluder" mocap="true" pos="0 0 -1">
          <geom type="box" size="0.05 0.05 0.008" rgba="0.35 0.35 0.35 1"
                contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    """)
    world.extend(props)
    for color, rgba, goal in zip(COLORS, RGBA, GOALS):
        body = ET.SubElement(world, "body", name=color, pos="0.45 0 0.019")
        ET.SubElement(body, "freejoint", name=color)
        ET.SubElement(body, "geom", name=color, type="box", size="0.019 0.019 0.019",
                      rgba=rgba, mass="0.036", friction="1.3 0.015 0.001")
        ET.SubElement(world, "site", name=f"{color}_zone", type="box",
                      pos=f"{goal[0]} {goal[1]} 0.001", size="0.049 0.049 0.001",
                      rgba="0.25 0.61 0.32 0.62")
    meshes = {mesh.attrib["file"]: (PANDA / "assets" / mesh.attrib["file"]).read_bytes()
              for mesh in root.findall("asset/mesh")}
    return ET.tostring(root, encoding="unicode"), meshes


class PandaSim:
    """One physics instance. Pose access exposes simulator privileged state."""

    def __init__(self, scene: tuple[str, dict[str, bytes]] | None = None,
                 render_size: tuple[int, int] = (HEIGHT, WIDTH)):
        xml, assets = scene_xml() if scene is None else scene
        self.model = mj.MjModel.from_xml_string(xml, assets)
        self.data = mj.MjData(self.model)
        self._ik = mj.MjData(self.model)
        self._renderer = None
        self._render_size = render_size
        self.tcp = self.model.site("tcp").id
        self.floor = self.model.geom("floor").id
        self.fingers = {self.model.body(label).id for label in ("left_finger", "right_finger")}
        self.robot = {self.model.body(label).id for label in
                      (*[f"link{i}" for i in range(1, 8)], "hand", "left_finger", "right_finger")}
        self.objects = {self.model.body(color).id for color in COLORS}
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.data.qpos[:7] = HOME
        mj.mj_forward(self.model, self.data)
        self.down = self.data.site_xmat[self.tcp].reshape(3, 3).copy()
        self.reset(0)

    def reset(self, seed: int, domain: str = "nominal") -> dict:
        if domain not in ("nominal", "wide"):
            raise ValueError(f"Unknown domain {domain!r}")
        rng = np.random.default_rng(seed)
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:9] = [*HOME, 0.04, 0.04]
        self.data.ctrl[:] = [*HOME, 255]
        spread = 0.026 if domain == "nominal" else 0.052
        initial = {}
        for color, lane in zip(COLORS, (0.15, -0.15)):
            xy = [0.42 + rng.uniform(-spread, spread), lane + rng.uniform(-spread, spread)]
            geom = self.model.geom(color)
            geom.friction[0] = 1.3 if domain == "nominal" else rng.uniform(0.65, 1.15)
            self.set_object(color, [*xy, HALF + 0.001])
            initial[color] = {"xyz": [*xy, HALF + 0.001], "friction": float(geom.friction[0])}
        mj.mj_step(self.model, self.data, nstep=75)
        mj.mj_forward(self.model, self.data)
        self.steps = self.collision_steps = 0
        self.last_collision = False
        return initial

    def set_object(self, color: str, xyz) -> None:
        joint = self.model.joint(color)
        qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.data.qpos[qpos:qpos + 7] = [*xyz, 1, 0, 0, 0]
        self.data.qvel[dof:dof + 6] = 0
        mj.mj_forward(self.model, self.data)

    def object_xyz(self, color: str) -> np.ndarray:
        return self.data.body(color).xpos.copy()

    def occlude(self, color: str) -> None:
        cube_top = self.object_xyz(color) + [0, 0, HALF]
        camera = self.data.cam_xpos[self.model.camera("overhead").id]
        fraction = (0.16 - cube_top[2]) / (camera[2] - cube_top[2])
        self.data.mocap_pos[0] = cube_top + fraction * (camera - cube_top)
        mj.mj_forward(self.model, self.data)

    def proprio(self) -> np.ndarray:
        return np.concatenate((self.data.qpos[:9], self.data.qvel[:9]))

    def endpoint(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp].copy()

    def ik(self, xyz, start=None) -> np.ndarray:
        """Solve a downward TCP pose in a scratch state using damped least squares."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not (
            0.30 <= xyz[0] <= 0.68 and abs(xyz[1]) <= 0.26 and 0.014 <= xyz[2] <= 0.30
        ):
            raise ValueError(f"TCP target outside workspace: {xyz}")
        data = self._ik
        data.qpos[:] = self.data.qpos
        data.qpos[:7] = HOME if start is None else start
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jp)
        for _ in range(100):
            mj.mj_fwdPosition(self.model, data)
            current = data.site_xmat[self.tcp].reshape(3, 3)
            pos_error = xyz - data.site_xpos[self.tcp]
            rot_error = np.cross(current.T, self.down.T).sum(axis=0) / 2
            if np.linalg.norm(pos_error) < 0.00035 and np.linalg.norm(rot_error) < 0.004:
                return data.qpos[:7].copy()
            mj.mj_jacSite(self.model, data, jp, jr, self.tcp)
            jac = np.vstack((jp[:, :7], 0.35 * jr[:, :7]))
            error = np.concatenate((pos_error, 0.35 * rot_error))
            update = jac.T @ np.linalg.solve(jac @ jac.T + 0.0016 * np.eye(6), error)
            data.qpos[:7] = np.clip(data.qpos[:7] + np.clip(update, -0.15, 0.15),
                                   self.low[:7] + 0.001, self.high[:7] - 0.001)
        raise ValueError(f"IK did not converge at {xyz}")

    def step(self, command, allowed_object: str | None = None) -> None:
        command = np.asarray(command, dtype=float)
        if command.shape != (8,) or not np.isfinite(command).all():
            raise ValueError("Expected seven finite arm targets and one gripper target")
        allowed_body = None if allowed_object is None else self.model.body(allowed_object).id
        start = self.data.ctrl.copy()
        target = np.clip(command, self.low, self.high)
        target[:7] = start[:7] + np.clip(target[:7] - start[:7], -0.09, 0.09)
        self.last_collision = False
        for index in range(SUBSTEPS):
            self.data.ctrl[:] = start + (target - start) * ((index + 1) / SUBSTEPS)
            mj.mj_step(self.model, self.data)
            self.last_collision |= self._unexpected_contact(allowed_body)
        mj.mj_forward(self.model, self.data)
        self.steps += 1
        self.collision_steps += int(self.last_collision)

    def _unexpected_contact(self, allowed_body: int | None) -> bool:
        for contact in self.data.contact:
            geom1, geom2 = contact.geom1, contact.geom2
            body1, body2 = map(int, self.model.geom_bodyid[[geom1, geom2]])
            for robot, other, geom in ((body1, body2, geom2), (body2, body1, geom1)):
                if robot not in self.robot:
                    continue
                if geom == self.floor or other in self.robot:
                    return True
                if other in self.objects and (other != allowed_body or robot not in self.fingers):
                    return True
        return False

    def placed(self, color: str) -> bool:
        xyz = self.object_xyz(color)
        goal = GOALS[COLORS.index(color)]
        dof = int(self.model.joint(color).dofadr[0])
        return bool(np.max(np.abs(xyz[:2] - goal[:2])) < 0.036
                    and abs(xyz[2] - HALF) < 0.012
                    and np.linalg.norm(self.data.qvel[dof:dof + 3]) < 0.05)

    def render(self, camera: str = "overhead", depth: bool = False) -> np.ndarray:
        if self._renderer is None:
            height, width = self._render_size
            self._renderer = mj.Renderer(self.model, height=height, width=width)
        if depth:
            self._renderer.enable_depth_rendering()
        else:
            self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def rgbd_location(sim: PandaSim, color: str) -> np.ndarray:
    """Locate a colored tabletop cube from RGB and metric depth using camera calibration."""
    rgb = sim.render().astype(np.int16)
    r, g, b = np.moveaxis(rgb, -1, 0)
    mask = (r > g + 42) & (r > b + 42) if color == "red" else (b > r + 42) & (b > g + 32)
    row, col = np.nonzero(mask)
    if len(row) < 20:
        raise ValueError(f"No visible {color} cube in overhead camera")
    depth = sim.render(depth=True)[row, col]
    camera = sim.model.camera("overhead").id
    focal = HEIGHT / (2 * np.tan(np.deg2rad(sim.model.cam_fovy[camera]) / 2))
    camera_points = np.column_stack(((col + 0.5 - WIDTH / 2) * depth / focal,
                                     (HEIGHT / 2 - row - 0.5) * depth / focal, -depth))
    points = camera_points @ sim.data.cam_xmat[camera].reshape(3, 3).T + sim.data.cam_xpos[camera]
    top = points[np.abs(points[:, 2] - 2 * HALF) < 0.008]
    if len(top) < 20:
        raise ValueError(f"No tabletop depth surface for {color} cube")
    center = np.median(top, axis=0)
    center[2] -= HALF
    return center
