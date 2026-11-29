import mujoco
import numpy as np
import pytest
from inspect_robots import eval as run_eval

from social_hri import grading
from social_hri.embodiment import HriEmbodiment
from social_hri.models import ReplayModel
from social_hri.observe import live_camera, policy_image, project, tag_anchors
from social_hri.policy import SYSTEM_PROMPT, CodePolicy
from social_hri.scene import POLICY_CAMERA, item_joint
from social_hri.skills import GRIP, OPEN, Skills
from social_hri.tasks import t1_episodes, t4_episodes, to_task


class Capture:
    """Minimal log sink keeping each trial's record."""

    def __init__(self):
        self.records = {}

    def on_eval_start(self, spec): ...

    def on_trial_start(self, scene_id, epoch): ...

    def log_step(self, t, observation, action, result): ...

    def on_eval_end(self, log): ...

    def on_trial_end(self, record):
        self.records[record.scene_id] = record


@pytest.fixture(scope="module")
def episode(sim):
    return t1_episodes(sim, n_layouts=1, seed=0)[0]


def labels(episode):
    target = episode.answer["target_item"]
    right = episode.spec.item(target).label
    wrong = next(item.label for item in episode.spec.items if item.name != target)
    return right, wrong


def run_code(sim, episode, tmp_path, *replies):
    task = to_task("t1-test", [episode])
    capture = Capture()
    policy = CodePolicy(ReplayModel({episode.id: list(replies)}))
    run_eval(task, policy, HriEmbodiment([episode], sim=sim), log_dir=str(tmp_path), sinks=[capture])
    record = capture.records[episode.id]
    return grading.pick_outcome(record, task.scenes[0].target), record


def pick(label):
    return f'def policy(robot):\n    robot.pick("{label}")\n    return robot.finish()\n'


def test_correct_pick_succeeds(sim, episode, tmp_path):
    outcome, record = run_code(sim, episode, tmp_path, pick(labels(episode)[0]))
    assert outcome.category == grading.SUCCESS and outcome.held == episode.answer["target_item"]
    assert record.termination_reason == "done"


def test_wrong_cup_is_a_selection_error_even_if_lifted(sim, episode, tmp_path):
    outcome, _ = run_code(sim, episode, tmp_path, pick(labels(episode)[1]))
    assert outcome.category == grading.WRONG_SELECTION
    assert outcome.held is not None and not outcome.selection_correct


def test_closing_on_air_is_an_empty_grasp(sim, episode, tmp_path, monkeypatch):
    target = episode.answer["target_item"]
    real = Skills.pick

    def pick_after_the_cup_moved(self, *args, **kwargs):
        actions = real(self, *args, **kwargs)
        joint = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, item_joint(target))
        address = sim.model.jnt_qposadr[joint]
        sim.data.qpos[address] += 0.15 if sim.data.qpos[address] < 0.55 else -0.15
        return actions

    monkeypatch.setattr(Skills, "pick", pick_after_the_cup_moved)
    outcome, _ = run_code(sim, episode, tmp_path, pick(labels(episode)[0]))
    assert outcome.category == grading.EMPTY_GRASP and outcome.selection_correct


def test_letting_go_after_the_lift_is_a_drop(sim, episode, tmp_path, monkeypatch):
    def open_gripper(self, state, target):
        action = np.array(state, dtype=float)
        action[GRIP[self.held_side]] = OPEN
        return [action.copy() for _ in range(30)]

    monkeypatch.setattr(Skills, "present", open_gripper)
    code = f'def policy(robot):\n    robot.pick("{labels(episode)[0]}")\n    robot.present("A")\n    return robot.finish()\n'
    outcome, _ = run_code(sim, episode, tmp_path, code)
    assert outcome.category == grading.DROPPED and outcome.held is None


def test_rejected_code_uses_the_reply_budget_and_selects_nothing(sim, episode, tmp_path):
    outcome, record = run_code(sim, episode, tmp_path, "import os", "def policy(robot):\n    return 1 +\n", "no code here")
    assert outcome.category == grading.NO_SELECTION and outcome.detail == "response_budget_exhausted"
    assert record.termination_reason == "give_up" and len(record.steps) == 0


def test_a_rejected_reply_can_be_corrected_within_the_budget(sim, episode, tmp_path):
    outcome, record = run_code(sim, episode, tmp_path, "def policy(robot):\n    robot.fly()\n", pick(labels(episode)[0]))
    assert outcome.category == grading.SUCCESS
    assert [bool(r["error"]) for r in record.policy_transcript["responses"]] == [True, False]


def test_model_request_carries_no_answer(sim, episode):
    policy = CodePolicy(ReplayModel({}))
    embodiment = HriEmbodiment([episode], sim=sim)
    policy.bind(embodiment.info)
    task = to_task("t1-test", [episode])
    policy.reset(task.scenes[0])
    request = policy._request(embodiment.reset(task.scenes[0]))
    text = request.system + request.text
    for hidden in (*(item.name for item in episode.spec.items), "target_item", "camera_relation", "cup_"):
        assert hidden not in text
    assert episode.instruction in request.text and request.image_png[:4] == b"\x89PNG"


def test_system_prompt_id_example_is_never_a_real_label(sim):
    # The prompt shows robot.pick("07") to say that IDs are strings; a label that could occur in a
    # scene would point at an object.
    assert 'robot.pick("07")' in SYSTEM_PROMPT
    episodes = [e for make in (t1_episodes, t4_episodes) for e in make(sim, 2, 0)]
    assert episodes and all(int(item.label) >= 10 for e in episodes for item in e.spec.items)


def test_ids_are_drawn_on_every_view_a_model_can_request(sim, episode):
    sim.load(episode.spec, seed=0)
    anchors = [anchor for _, anchor, _ in tag_anchors(sim.model, sim.data, episode.spec)]
    # The live pose of the policy camera must project like its specification.
    spec_pixels, _ = project(episode.spec.camera, anchors, sim.width, sim.height)
    live_pixels, _ = project(live_camera(sim.model, sim.data, POLICY_CAMERA), anchors, sim.width, sim.height)
    assert np.abs(spec_pixels - live_pixels).max() < 0.5
    assert not np.array_equal(policy_image(sim, "top"), sim.render("top"))
    # A wrist camera at rest may have no item in frame; it must still render.
    assert policy_image(sim, "right").shape == (sim.height, sim.width, 3)


def test_request_view_sends_the_named_camera_on_the_next_reply(sim, episode, tmp_path):
    look = 'def policy(robot):\n    return robot.request_view("wrist")\n'
    outcome, record = run_code(sim, episode, tmp_path, look, pick(labels(episode)[0]))
    responses = record.policy_transcript["responses"]
    assert [r["camera"] for r in responses] == ["scene", "wrist"]
    assert 'request_view("wrist")' in responses[1]["prompt"] and outcome.category == grading.SUCCESS
