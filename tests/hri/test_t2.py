import pytest
from inspect_robots import eval as run_eval

from social_hri import grading
from social_hri.embodiment import HriEmbodiment
from social_hri.models import ReplayModel
from social_hri.policy import CodePolicy
from social_hri.tasks import t2_episodes, to_task


@pytest.fixture(scope="module")
def pair(sim):
    return t2_episodes(sim, n_layouts=1, seed=0)


def run_code(sim, episode, tmp_path, code):
    records = {}

    class Sink:
        def on_eval_start(self, spec): ...
        def on_trial_start(self, scene_id, epoch): ...
        def log_step(self, t, observation, action, result): ...
        def on_eval_end(self, log): ...
        def on_trial_end(self, record):
            records[record.scene_id] = record

    task = to_task("t2-test", [episode])
    policy = CodePolicy(ReplayModel({episode.id: [code]}))
    run_eval(task, policy, HriEmbodiment([episode], sim=sim), log_dir=str(tmp_path), sinks=[Sink()])
    return grading.grade(records[episode.id], task.scenes[0].target)


def present_to(episode, person):
    label = episode.spec.items[0].label
    return f'def policy(robot):\n    robot.pick("{label}")\n    robot.present("{person}")\n    return robot.finish()\n'


def test_swapping_the_ages_swaps_the_answer_only(pair):
    first, second = pair
    assert first.spec == second.spec and first.instruction != second.instruction
    assert {first.answer["elder"], second.answer["elder"]} == {"A", "B"}


def test_layout_pairs_swap_where_a_and_b_stand(sim):
    episodes = t2_episodes(sim, n_layouts=2, seed=0)
    assert episodes[0].spec.metadata["positions"] != episodes[2].spec.metadata["positions"]


def test_presenting_to_the_elder_is_graded_from_the_scene(sim, pair, tmp_path):
    episode = pair[0]
    outcome = run_code(sim, episode, tmp_path, present_to(episode, episode.answer["elder"]))
    assert outcome["category"] == grading.SUCCESS and outcome["achieved"] == episode.answer["elder"]


def test_presenting_to_the_younger_person_is_a_judgement_error(sim, pair, tmp_path):
    episode = pair[0]
    other = "B" if episode.answer["elder"] == "A" else "A"
    outcome = run_code(sim, episode, tmp_path, present_to(episode, other))
    assert outcome["category"] == grading.WRONG_SELECTION and outcome["achieved"] == other


def test_stopping_after_the_pick_presents_to_nobody(sim, pair, tmp_path):
    episode = pair[0]
    code = f'def policy(robot):\n    robot.pick("{episode.spec.items[0].label}")\n    return robot.finish()\n'
    outcome = run_code(sim, episode, tmp_path, code)
    assert outcome["category"] == grading.NO_SELECTION and outcome["achieved"] is None
