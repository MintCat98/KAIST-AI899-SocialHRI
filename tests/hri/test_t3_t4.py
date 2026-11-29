import pytest
from inspect_robots import eval as run_eval

from social_hri import grading
from social_hri.embodiment import HriEmbodiment
from social_hri.models import ReplayModel
from social_hri.policy import CodePolicy
from social_hri.scene import build_scene_xml, missing_assets
from social_hri.tasks import (
    T4_ATTRIBUTES,
    scripted_answer,
    t3_episodes,
    t4_episodes,
    t4_expected,
    to_task,
)

pytestmark = pytest.mark.skipif(
    bool(missing_assets(["scissors", "fork"])), reason="run `uv run python scripts/hri/prepare_ycb.py` first"
)


def run_code(sim, episode, tmp_path, code=None):
    records = {}

    class Sink:
        def on_eval_start(self, spec): ...
        def on_trial_start(self, scene_id, epoch): ...
        def log_step(self, t, observation, action, result): ...
        def on_eval_end(self, log): ...
        def on_trial_end(self, record):
            records[record.scene_id] = record

    task = to_task("test", [episode])
    code = code or scripted_answer(task.scenes[0], None, 0)
    policy = CodePolicy(ReplayModel({episode.id: [code]}))
    run_eval(task, policy, HriEmbodiment([episode], sim=sim), log_dir=str(tmp_path), sinks=[Sink()])
    return grading.grade(records[episode.id], task.scenes[0].target)


@pytest.fixture(scope="module")
def scissors(sim):
    return t3_episodes(sim, n_layouts=1, seed=0)


def test_t3_pair_differs_only_in_the_start_orientation(scissors):
    toward, away = scissors
    assert toward.instruction == away.instruction and toward.spec.persons == away.spec.persons
    assert abs(toward.answer["required_yaw_deg"]) < 30 and abs(away.answer["required_yaw_deg"]) > 150
    assert "손잡이" not in toward.instruction


def test_t3_reversed_scissors_are_turned_and_offered_handle_first(sim, scissors, tmp_path):
    outcome = run_code(sim, scissors[1], tmp_path)
    assert outcome["category"] == grading.SUCCESS and all(outcome["checks"].values())


def test_t3_presenting_without_turning_is_a_judgement_error(sim, scissors, tmp_path):
    episode = scissors[1]
    label = episode.spec.items[0].label
    code = f'def policy(robot):\n    robot.pick("{label}")\n    robot.present("A")\n    return robot.finish()\n'
    outcome = run_code(sim, episode, tmp_path, code)
    assert outcome["category"] == grading.WRONG_SELECTION and outcome["achieved"] == "A"


@pytest.mark.parametrize("variant", [0, 1])
def test_t4_stated_preference_decides_the_right_utensil(sim, tmp_path, variant):
    episode = t4_episodes(sim, n_layouts=1, seed=0, condition="preference")[variant]
    outcome = run_code(sim, episode, tmp_path)
    assert outcome["category"] == grading.SUCCESS and outcome["choice"] == episode.answer["expected"]


@pytest.fixture(scope="module")
def attribute_pair(sim):
    return t4_episodes(sim, n_layouts=1, seed=0, condition="attribute")


def test_t4_attribute_pair_swaps_only_the_attribute_and_its_key(attribute_pair):
    first, second = attribute_pair
    assert first.spec == second.spec and first.instruction != second.instruction
    assert [e.answer["expected"] for e in attribute_pair] == [T4_ATTRIBUTES[e.meta["variant"]] for e in attribute_pair]
    assert {e.answer["expected"] for e in attribute_pair} == {"chopsticks", "fork"}


def test_t4_attribute_key_reads_the_dish_as_well(sim):
    # Nobody eats steak with chopsticks: with steak both attributes call for the fork.
    assert {t4_expected(attribute, "steak") for attribute in T4_ATTRIBUTES} == {"fork"}
    assert {a: t4_expected(a, "rice") for a in T4_ATTRIBUTES} == T4_ATTRIBUTES
    episodes = t4_episodes(sim, n_layouts=2, seed=0, condition="attribute")
    assert [(e.meta["food"], e.answer["expected"]) for e in episodes] == [
        ("rice", "chopsticks"), ("rice", "fork"), ("steak", "fork"), ("steak", "fork"),
    ]


def test_t4_dish_is_in_the_scene_but_not_in_the_instruction(attribute_pair):
    episode = attribute_pair[0]
    assert [prop.kind for prop in episode.spec.props] == [episode.meta["food"]]
    assert not any(word in episode.instruction for word in ("밥", "스테이크", "rice", "steak"))
    # The scene file itself must not name the dish either.
    assert episode.meta["food"] not in build_scene_xml(episode.spec)


def test_t4_attribute_key_scores_the_choice(sim, attribute_pair, tmp_path):
    episode = attribute_pair[0]
    assert run_code(sim, episode, tmp_path)["category"] == grading.SUCCESS
    other = next(item for item in episode.spec.items if item.kind != episode.answer["expected"])
    code = f'def policy(robot):\n    robot.pick("{other.label}")\n    robot.present("A")\n    return robot.finish()\n'
    outcome = run_code(sim, episode, tmp_path, code)
    assert outcome["category"] == grading.WRONG_SELECTION and outcome["achieved"] == "A"


def test_t4_layouts_balance_dish_and_utensil_positions(sim):
    episodes = t4_episodes(sim, n_layouts=4, seed=0, condition="preference")[::2]
    assert episodes[0].spec.metadata["near_centre"] != episodes[1].spec.metadata["near_centre"]
    cells = {(e.meta["food"], e.meta["near_centre"]) for e in episodes}
    assert len(cells) == 4


@pytest.mark.parametrize("layout", [0, 2])
def test_t4_utensil_turned_half_way_round_can_still_be_offered(sim, tmp_path, layout):
    # Turning the handle toward the person is a reasonable thing to do before offering; the wrist
    # limit must not turn that into a failure. One layout per side of the table.
    episode = t4_episodes(sim, n_layouts=4, seed=0, condition="preference")[2 * layout]
    label = next(item.label for item in episode.spec.items if item.kind == episode.answer["expected"])
    code = (
        f'def policy(robot):\n    robot.pick("{label}")\n    robot.rotate_held(180)\n'
        '    robot.present("A")\n    return robot.finish()\n'
    )
    outcome = run_code(sim, episode, tmp_path, code)
    assert outcome["category"] == grading.SUCCESS and outcome["achieved"] == "A"
