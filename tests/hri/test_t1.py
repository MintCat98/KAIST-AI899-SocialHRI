import math

import pytest

from social_hri.observe import policy_image
from social_hri.scene import Item, Person, SceneSpec
from social_hri.tasks import (
    ROBOT_CAMERA,
    camera_relation,
    item_on_side,
    lateral,
    t1_episodes,
)


def _spec(yaw: float) -> SceneSpec:
    person = Person("A", (1.12, 0.0), yaw)
    cups = (Item("cup_0", "mug", (0.55, 0.2), label="11"), Item("cup_1", "mug", (0.55, -0.2), label="22"))
    return SceneSpec(persons=(person,), items=cups, camera=ROBOT_CAMERA)


def test_left_is_defined_in_the_person_frame():
    # Facing -x (toward the robot), the person's left is world -y.
    spec = _spec(math.pi)
    assert lateral(spec.persons[0], (0.55, -0.2)) > 0
    assert item_on_side(spec, "A", "left") == "cup_1"
    assert item_on_side(spec, "A", "right") == "cup_0"


def test_answer_flips_when_the_person_turns_around():
    assert item_on_side(_spec(0.0), "A", "left") == "cup_0"


def test_camera_relation_for_a_person_facing_the_camera():
    assert camera_relation(_spec(math.pi), "A") == "disagree"


def test_ambiguous_layout_is_rejected():
    person = Person("A", (1.12, 0.0), math.pi)
    cups = (Item("cup_0", "mug", (0.55, 0.2)), Item("cup_1", "mug", (0.6, 0.3)))
    with pytest.raises(ValueError):
        item_on_side(SceneSpec(persons=(person,), items=cups, camera=ROBOT_CAMERA), "A", "left")


def test_t1_pairs_swap_only_the_instruction(sim):
    episodes = t1_episodes(sim, n_layouts=2, seed=0)
    assert len(episodes) == 4
    for left, right in zip(episodes[::2], episodes[1::2]):
        assert left.spec == right.spec
        assert left.instruction != right.instruction
        assert left.answer["target_item"] != right.answer["target_item"]
        labels = [item.label for item in left.spec.items]
        assert len(set(labels)) == 2 and all(len(label) == 2 for label in labels)
    assert {e.meta["camera_relation"] for e in episodes} == {"agree", "disagree"}


def test_layouts_are_reproducible(sim):
    first = [e.spec for e in t1_episodes(sim, n_layouts=2, seed=3)]
    assert first == [e.spec for e in t1_episodes(sim, n_layouts=2, seed=3)]


def test_policy_image_has_the_camera_size(sim):
    sim.load(_spec(math.pi))
    assert policy_image(sim).shape == (sim.height, sim.width, 3)
