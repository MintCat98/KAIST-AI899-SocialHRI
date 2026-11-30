import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from inspect_robots.policy_adapter import ToolAdapter

from social_hri import eef
from social_hri.embodiment import CAMERAS, HriEmbodiment
from social_hri.ik import SIDES
from social_hri.scene import missing_assets
from social_hri.skills import ARM, GRIP
from social_hri.tasks import t1_episodes, to_task

SCAN = Path(__file__).parents[2] / "scripts" / "hri" / "scan_eef_box.py"


@pytest.fixture(scope="module")
def episode(sim):
    return t1_episodes(sim, n_layouts=1, seed=0)[0]


class Rig:
    """The eef embodiment with the agent's tool layer, played without a model."""

    def __init__(self, sim, episode):
        self.sim = sim
        self.embodiment = HriEmbodiment([episode], sim=sim, control="eef")
        self.scene = to_task("t1-eef", [episode]).scenes[0]
        self.observation = self.embodiment.reset(self.scene, seed=0)
        self.adapter = ToolAdapter()
        self.adapter.bind(self.embodiment.info)
        self.adapter.start_trial()
        self.trace = None

    def call(self, **targets):
        return self.adapter.tools.execute("move_to", json.dumps({"targets": targets, "note": "test"}), self.observation)

    def move(self, **targets):
        result = self.call(**targets)
        assert result.error is None, result.error
        for action in result.chunk.actions:
            step = self.embodiment.step(action)
        self.observation, self.trace = step.observation, step.info
        return self.observation


@pytest.fixture
def rig(sim, episode):
    return Rig(sim, episode)


def test_a_model_gets_motion_tools_and_no_skills(rig):
    info = rig.embodiment.info
    assert {tool.name for tool in rig.adapter.tools} == {"move_to", "sleep", "done", "give_up"}
    assert info.action_space.semantics.control_mode == "eef_abs_pose"
    assert info.action_space.semantics.dim_labels == eef.EEF_LABELS
    assert [camera.name for camera in info.observation_space.cameras] == list(CAMERAS)
    assert set(rig.observation.images) == set(CAMERAS)
    assert info.observation_space.state_keys == {"eef_state", "joint_pos"}


def test_reset_pose_is_inside_the_box_and_the_zero_of_orientation(rig):
    state = rig.observation.state["eef_state"]
    assert np.all(state >= eef.EEF_LOW) and np.all(state <= eef.EEF_HIGH)
    for side in SIDES:
        pose = state[ARM[side]]
        pad = rig.embodiment._pad_centre(side) - rig.sim.skills.kin[side].base_pos
        assert np.allclose(pose[:3], pad, atol=1e-6)
        assert np.allclose(pose[3:], 0.0, atol=1e-6)
        assert state[GRIP[side]] == pytest.approx(1.0, abs=0.02)


def test_docs_name_the_pitch_that_points_the_gripper_down(rig):
    approach = rig.embodiment._trackers["right"].reference[:, 2]
    lean = math.atan2(approach[0], -approach[2])
    assert f"leans {lean:.2f} rad forward" in eef.DOCS and f"pitch = -{lean:.2f}" in eef.DOCS


def test_angles_round_trip_inside_the_box():
    rng = np.random.default_rng(0)
    for yaw, pitch, roll in rng.uniform(eef.EEF_LOW[3:6], eef.EEF_HIGH[3:6], size=(200, 3)):
        assert np.allclose(eef.relative_angles(eef.relative_rotation(yaw, pitch, roll)), (yaw, pitch, roll), atol=1e-9)


def test_a_move_reaches_its_cartesian_target(rig):
    target = {"right_x": 0.25, "right_y": 0.10, "right_z": 0.15, "right_yaw": 0.5, "right_pitch": -0.77}
    observation = rig.move(**target)
    state = dict(zip(eef.EEF_LABELS, observation.state["eef_state"], strict=True))
    assert all(abs(state[name] - value) < 0.01 for name, value in target.items() if name[-1] in "xyz")
    assert all(abs(state[name] - value) < 0.03 for name, value in target.items() if name[-1] not in "xyz")
    assert abs(state["left_x"] - rig.observation.state["eef_state"][0]) < 1e-3
    report = observation.extra["motion_report"]
    assert report["complete"] and report["arms"]["right"]["cause"] == "on_target"
    assert report["lines"][-1] == "motion report (right arm): on target."


def test_a_target_outside_the_box_is_refused_before_any_motion(rig):
    result = rig.call(right_x=0.9)
    assert result.chunk is None and "right_x" in result.error


def test_a_target_the_arm_cannot_pose_is_reported_to_the_model(rig):
    observation = rig.move(right_x=0.55, right_y=0.50, right_z=0.40)
    record = observation.extra["motion_report"]["arms"]["right"]
    assert record["cause"] == "unreachable" and record["solution_error_m"] > 0.01
    assert "change the target rather than re-sending it" in observation.extra["motion_report"]["lines"][-1]


def test_a_target_out_of_reach_stops_the_arm_without_winding_it_up(rig):
    # Straight down at this height is just beyond the wrist limit. Following it used to walk the base
    # joint round by 2.5 rad, after which no target could be reached any more.
    rig.move(right_x=0.22, right_y=0.26, right_z=0.15, right_pitch=-0.77)
    assert abs(rig.observation.state["joint_pos"][ARM["right"]][0]) < 1.5
    home = {"right_x": 0.12, "right_y": 0.05, "right_z": 0.18, "right_yaw": 0.0, "right_pitch": 0.0, "right_roll": 0.0}
    observation = rig.move(**home)
    state = dict(zip(eef.EEF_LABELS, observation.state["eef_state"], strict=True))
    assert all(abs(state[name] - value) < 0.02 for name, value in home.items())
    assert observation.extra["motion_report"]["arms"]["right"]["cause"] == "on_target"


def test_eef_targets_can_grasp_and_lift_a_cup(rig):
    item = rig.scene.target.spec["target_item"]
    pos, _ = rig.sim.item_pose(item)
    side = min(SIDES, key=lambda s: abs(rig.sim.skills.kin[s].base_pos[1] - pos[1]))
    x, y, _ = pos - rig.sim.skills.kin[side].base_pos
    rig.move(**{f"{side}_x": x, f"{side}_y": y, f"{side}_z": 0.20, f"{side}_pitch": -0.77})
    rig.move(**{f"{side}_z": 0.06})
    rig.move(**{f"{side}_gripper": 0.0})
    rig.move(**{f"{side}_z": 0.20})
    state = rig.trace["items"][item]
    assert state["grasped_by"] == side and state["lift"] >= 0.04
    assert rig.trace["gripper_cmd"][side] == 0.0
    # The squeeze shows in the readback, which is how a model can tell it holds something.
    assert rig.observation.state["eef_state"][GRIP[side]] > 0.1


@pytest.mark.skipif(bool(missing_assets(["scissors", "fork"])), reason="run `uv run python scripts/hri/prepare_ycb.py` first")
def test_the_box_contains_every_pose_the_scripted_solutions_end_in(sim):
    spec = importlib.util.spec_from_file_location("scan_eef_box", SCAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, key = module.scan(sim, layouts=2)
    for side in SIDES:
        poses = np.array(key[side])
        assert len(poses)
        low, high = eef.EEF_LOW[ARM[side]], eef.EEF_HIGH[ARM[side]]
        assert np.all(poses >= low) and np.all(poses <= high), (side, poses.min(axis=0), poses.max(axis=0))
