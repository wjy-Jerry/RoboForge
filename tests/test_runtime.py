import json

import numpy as np
import pytest

from roboforge.cli import main
from roboforge.data import collect, validate
from roboforge.runtime import Plan, Sort, episode, rule_plan
from roboforge.sim import PandaSim, rgbd_location


@pytest.fixture(scope="module")
def sim():
    with PandaSim() as environment:
        yield environment


def test_rule_plan_is_ordered_and_strict():
    assert rule_plan("分拣蓝色再红色") == Plan((Sort("blue"), Sort("red")))
    with pytest.raises(ValueError):
        rule_plan("Do not move red")
    with pytest.raises(ValueError):
        rule_plan("sort red then red")


def test_seed_and_controls(sim):
    assert sim.reset(19) == sim.reset(19)
    assert sim.reset(19) != sim.reset(20)
    initial_time = sim.data.time
    with pytest.raises(ValueError):
        sim.ik([10, 0, 0])
    with pytest.raises(ValueError):
        sim.step([np.nan] * 8)
    assert sim.data.time == initial_time


def test_real_contact_sort_and_grasp_recovery(sim):
    plan = rule_plan("sort both")
    no_retry = episode(sim, plan, 4, perturbation="grasp-slip", recovery=False)
    assert not no_retry["success"]
    assert no_retry["attempts"][0]["reason"] == "grasp_failed"
    retry = episode(sim, plan, 4, perturbation="grasp-slip", recovery=True)
    assert retry["success"]
    assert retry["attempts"][1]["attempt"] == 2
    assert sim.placed("red") and sim.placed("blue")


@pytest.mark.rendering
def test_rgbd_localization_and_occlusion(sim):
    sim.reset(4)
    for color in ("red", "blue"):
        np.testing.assert_allclose(rgbd_location(sim, color), sim.object_xyz(color), atol=0.012)
    sim.occlude("red")
    with pytest.raises(ValueError):
        rgbd_location(sim, "red")


@pytest.mark.rendering
def test_rgbd_recovery_after_target_moves(sim):
    result = episode(sim, rule_plan("sort both"), 9240, perturbation="relocate", percept="rgbd")
    assert result["success"]
    assert not result["privileged_state"]
    assert [attempt["success"] for attempt in result["attempts"]] == [False, True, True]


def test_skill_boundary_resume(tmp_path, capsys):
    snapshot = tmp_path / "pause.json"
    assert main(["demo", "--seed", "4", "--snapshot", str(snapshot), "--pause-after", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["interrupted"]
    assert main(["demo", "--resume", str(snapshot)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert main(["demo", "--seed", "4"]) == 0
    control = json.loads(capsys.readouterr().out)
    assert result["events"] == control["events"]
    assert result["final"] == control["final"]


def test_dataset_split_interventions_and_hash(tmp_path):
    directory = tmp_path / "data"
    manifest = collect(directory, 16, include_fault=True)
    assert validate(directory) == manifest
    assert len({row["seed"] for row in manifest["episodes"]}) == 16
    failures = [row for row in manifest["episodes"] if not row["success"]]
    assert len(failures) == 2
    damaged = directory / manifest["episodes"][0]["file"]
    with damaged.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate(directory)
