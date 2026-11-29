import pytest

from social_hri import grading
from social_hri.tasks import t2_episodes


@pytest.fixture(scope="module")
def pair(sim):
    return t2_episodes(sim, n_layouts=1, seed=0)


def present_to(episode, person):
    return [("pick", {"object_id": episode.spec.items[0].label}), ("present", {"person_id": person})]


def test_swapping_the_ages_swaps_the_answer_only(pair):
    first, second = pair
    assert first.spec == second.spec and first.instruction != second.instruction
    assert {first.answer["elder"], second.answer["elder"]} == {"A", "B"}


def test_layout_pairs_swap_where_a_and_b_stand(sim):
    episodes = t2_episodes(sim, n_layouts=2, seed=0)
    assert episodes[0].spec.metadata["positions"] != episodes[2].spec.metadata["positions"]


def test_presenting_to_the_elder_is_graded_from_the_scene(pair, play):
    episode = pair[0]
    outcome, _ = play(episode, present_to(episode, episode.answer["elder"]))
    assert outcome["category"] == grading.SUCCESS and outcome["achieved"] == episode.answer["elder"]


def test_presenting_to_the_younger_person_is_a_judgement_error(pair, play):
    episode = pair[0]
    other = "B" if episode.answer["elder"] == "A" else "A"
    outcome, _ = play(episode, present_to(episode, other))
    assert outcome["category"] == grading.WRONG_SELECTION and outcome["choice"] == other and outcome["achieved"] == other


def test_stopping_after_the_pick_presents_to_nobody(pair, play):
    episode = pair[0]
    outcome, _ = play(episode, present_to(episode, "A")[:1])
    assert outcome["category"] == grading.NO_SELECTION and outcome["achieved"] is None


def test_the_way_past_the_other_person_is_not_read_as_a_choice(sim, play):
    # In this layout the cup passes within 15 cm of the other presentation point on its way.
    episodes = t2_episodes(sim, n_layouts=1, seed=0)
    assert all(play(episode)[0]["choice"] == episode.answer["elder"] for episode in episodes)
