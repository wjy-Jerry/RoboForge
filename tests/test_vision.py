import json

import numpy as np
import pytest

from roboforge.runtime import RobotSkills, Sort
from roboforge.vision_data import SCHEMA, SCHEDULE, VisionRecorder
from roboforge.vision_eval import FAULT_TICKS, SUITE, EvaluationScene, Trial
from roboforge.vision_scene import IMAGE_SIZE, PROFILES, STRIDE, VisionScene


def test_profiles_and_benchmark_seeds_are_disjoint():
    recorded = {s for _, first, count in SCHEDULE for s in range(first, first + count)}
    assert len(recorded) == sum(count for _, _, count in SCHEDULE)
    assert not recorded & {s for _, first, _ in SUITE for s in range(first, first + 24)}
    assert all(PROFILES[name].split == "test" for name, _, _ in SUITE)
    assert {PROFILES[name].split for name, _, _ in SCHEDULE} == {"train", "validation", "test"}


def test_fault_is_scheduled_once_and_uses_configured_task():
    trial = Trial("test-position", 55100, 1, "relocate")
    with EvaluationScene("box") as sim:
        initial = sim.prepare(trial)
        pose = sim.object_xyz("blue")
        command = sim.data.ctrl.copy()
        for _ in range(FAULT_TICKS["relocate"] + 1):
            sim.step(command, "blue")
        assert len(sim.interventions) == 1
        assert sim.interventions[0]["tick"] == FAULT_TICKS["relocate"]
        np.testing.assert_allclose(sim.object_xyz("blue")[:2] - pose[:2], [-0.035, -0.045], atol=0.001)
        assert initial == sim.prepare(trial)


@pytest.mark.rendering
def test_camera_frame_and_action_alignment(tmp_path):
    with VisionScene("box") as sim:
        config = sim.configure("validation", 43000, 0)
        observation, z, q = sim.sensors()
        assert observation.shape == (*IMAGE_SIZE, 3) and observation.dtype == np.uint8
        assert z.shape == IMAGE_SIZE and np.isfinite(z).all()
        assert len(config["camera_quaternion"]) == 4
        recorder = VisionRecorder()
        result = RobotSkills(sim, observer=recorder).execute(Sort("red"), sim.object_xyz("red"))
        assert result.success
        file = tmp_path / "episode.npz"
        recorder.save(file)
    with np.load(file, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["rgb"][0], observation)
        np.testing.assert_array_equal(data["depth_m"][0], z)
        np.testing.assert_array_equal(data["proprio"][0], q)
        np.testing.assert_array_equal(data["tick"], np.arange(52) * STRIDE)
        assert data["action"][0, 7] == 255 and np.any(data["action"][:, 7] == 0)


def test_archive_never_opens_test_episode(tmp_path):
    pytest.importorskip("torch")
    from roboforge.vision_train import Archive

    shape = (2, *IMAGE_SIZE)
    np.savez(tmp_path / "train.npz", rgb=np.zeros((*shape, 3), dtype=np.uint8),
             depth_m=np.zeros(shape, dtype=np.float32), proprio=np.zeros((2, 18)),
             previous=np.zeros((2, 8)), action=np.zeros((2, 8)), oracle=np.zeros((2, 32)), phase=np.zeros(2))
    rows = [dict(split="train", success=True, file="train.npz", frames=2, task=0, seed=30000),
            dict(split="test", success=True, file="must-not-read.npz", frames=2, task=0, seed=34000)]
    (tmp_path / "manifest.json").write_text(json.dumps(dict(schema=SCHEMA, episodes=rows)), encoding="utf-8")
    archive = Archive(tmp_path, "cpu")
    assert list(archive.slices) == [30000]


@pytest.mark.parametrize(("mode", "channels", "horizon"), [("rgb", 3, 1), ("rgbd", 4, 1), ("chunk", 4, 4)])
def test_image_policy_checkpoint_and_prediction(tmp_path, mode, channels, horizon):
    torch = pytest.importorskip("torch")
    from roboforge.vision_train import Actor, build, inputs

    torch.set_num_threads(1)
    checkpoint = tmp_path / "tiny.pt"
    torch.save(dict(mode=mode, parameters=build(mode).state_dict(),
                    norms=dict(mean=torch.zeros(28), std=torch.ones(28),
                               action_mean=torch.zeros(7), action_std=torch.ones(7))), checkpoint)
    rgb = np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8)
    depth = None if mode == "rgb" else np.full(IMAGE_SIZE, .6, dtype=np.float32)
    x = inputs(torch.tensor(rgb)[None], None if depth is None else torch.tensor(depth)[None], mode)
    assert x.shape == (1, channels, *IMAGE_SIZE)
    prediction = Actor(checkpoint).vision(rgb, depth, np.zeros(18, dtype=np.float32),
                                          np.zeros(8, dtype=np.float32), 0)
    assert prediction.shape == (horizon, 8)
    assert np.isfinite(prediction).all() and set(prediction[:, 7]) <= {0, 255}
