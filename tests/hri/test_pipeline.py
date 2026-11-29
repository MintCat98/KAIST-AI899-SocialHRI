import mujoco
import numpy as np
import pytest

from social_hri import grading
from social_hri.scene import item_joint
from social_hri.skills import GRIP, OPEN, Skills
from social_hri.tasks import t1_episodes


@pytest.fixture(scope="module")
def episode(sim):
    return t1_episodes(sim, n_layouts=1, seed=0)[0]


def labels(episode):
    target = episode.answer["target_item"]
    right = episode.spec.item(target).label
    wrong = next(item.label for item in episode.spec.items if item.name != target)
    return right, wrong


def pick(label):
    return [("pick", {"object_id": label})]


def test_correct_pick_succeeds(episode, play):
    outcome, record = play(episode, pick(labels(episode)[0]))
    assert outcome["category"] == grading.SUCCESS and outcome["achieved"] == episode.answer["target_item"]
    assert record.termination_reason == "done"


def test_wrong_cup_is_a_selection_error_even_if_lifted(episode, play):
    outcome, _ = play(episode, pick(labels(episode)[1]))
    assert outcome["category"] == grading.WRONG_SELECTION
    assert outcome["achieved"] is not None and not outcome["choice_correct"]


def test_closing_on_air_is_an_empty_grasp_aimed_at_nothing(sim, episode, play, monkeypatch):
    target = episode.answer["target_item"]
    real = Skills.pick

    def pick_after_the_cup_moved(self, *args, **kwargs):
        actions = real(self, *args, **kwargs)
        joint = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, item_joint(target))
        address = sim.model.jnt_qposadr[joint]
        sim.data.qpos[address] += 0.15 if sim.data.qpos[address] < 0.55 else -0.15
        return actions

    monkeypatch.setattr(Skills, "pick", pick_after_the_cup_moved)
    outcome, _ = play(episode, pick(labels(episode)[0]))
    # The gripper closed 15 cm from the cup: nothing shows which cup was meant.
    assert outcome["category"] == grading.NO_SELECTION and outcome["choice"] is None


def test_a_grasp_that_misses_by_little_still_shows_the_choice(sim, episode, play, monkeypatch):
    target = episode.answer["target_item"]
    real = Skills.pick

    def pick_after_the_cup_slid(self, *args, **kwargs):
        actions = real(self, *args, **kwargs)
        joint = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, item_joint(target))
        address = sim.model.jnt_qposadr[joint]
        sim.data.qpos[address] += 0.06 if sim.data.qpos[address] < 0.55 else -0.06
        return actions

    monkeypatch.setattr(Skills, "pick", pick_after_the_cup_slid)
    outcome, _ = play(episode, pick(labels(episode)[0]))
    assert outcome["choice"] == target and outcome["choice_correct"] and not outcome["success"]


def test_letting_go_after_the_lift_is_a_drop(episode, play, monkeypatch):
    def open_gripper(self, state, target):
        action = np.array(state, dtype=float)
        action[GRIP[self.held_side]] = OPEN
        return [action.copy() for _ in range(30)]

    monkeypatch.setattr(Skills, "present", open_gripper)
    outcome, _ = play(episode, [*pick(labels(episode)[0]), ("present", {"person_id": "A"})])
    assert outcome["category"] == grading.DROPPED and outcome["achieved"] is None


def test_a_failed_skill_does_not_stop_the_rest_of_the_plan(episode, play):
    outcome, record = play(episode, [("pick", {"object_id": "no such id"}), *pick(labels(episode)[0])])
    assert [call["ok"] for call in record.policy_transcript["skills"]] == [False, True]
    assert outcome["category"] == grading.SUCCESS


def test_doing_nothing_selects_nothing(episode, play):
    outcome, record = play(episode, [])
    assert outcome["category"] == grading.NO_SELECTION and len(record.steps) == 0
