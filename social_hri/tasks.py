"""Episode definitions: scene layouts, instructions and hidden answers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from inspect_robots.scene import Scene, Target
from inspect_robots.task import Task

from .grading import SCORERS
from .observe import items_in_view, project
from .scene import Camera, Item, Person, SceneSpec

ROBOT_CAMERA = Camera((0.05, 0.0, 1.95), (0.95, 0.0, 1.0), 66.0)

# Where an item may rest so that an arm can reach it.
ITEM_X = (0.38, 0.72)
ITEM_Y = (-0.45, 0.45)
MIN_LATERAL = 0.10
MIN_ITEM_GAP = 0.20
MIN_PALM_GAP = 0.13
# Distance in front of the person where cups go; beside the table they sit beyond the offered hand.
_CUP_FORWARD = {"opposite": (0.50, 0.70), "side_pos": (0.62, 0.82), "side_neg": (0.62, 0.82)}

T1 = "t1_left_right_cup"
T2 = "t2_elder_first"
T2_AGES = (72, 24)
_SIDE_KO = {"left": "왼쪽", "right": "오른쪽"}
# (placement, view) per layout; cycled so every pilot set mixes both camera relations.
_T1_SCHEDULE = (
    ("opposite", "robot"),
    ("opposite", "behind"),
    ("side_pos", "robot"),
    ("opposite", "robot"),
    ("side_neg", "behind"),
)


@dataclass(frozen=True)
class Episode:
    id: str
    task: str
    spec: SceneSpec
    # Everything below `instruction` is hidden from the model.
    instruction: str
    answer: dict
    meta: dict = field(default_factory=dict)


def lateral(person: Person, xy) -> float:
    """Signed offset along the person's left axis; positive means the person's left."""
    return float(person.left[:2] @ (np.asarray(xy, dtype=float) - person.xy))


def item_on_side(spec: SceneSpec, person_id: str, side: str) -> str:
    """The single item on the given side of the person, by the left-axis dot product."""
    person = spec.person(person_id)
    sign = 1.0 if side == "left" else -1.0
    matches = [item.name for item in spec.items if sign * lateral(person, item.xy) > 0]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one item on the person's {side}, found {matches}")
    return matches[0]


def image_left_item(spec: SceneSpec, width: int = 960, height: int = 720) -> str:
    """The item drawn further left in the policy image."""
    pixels, _ = project(spec.camera, [[*item.xy, 0.8] for item in spec.items], width, height)
    return spec.items[int(np.argmin(pixels[:, 0]))].name


def camera_relation(spec: SceneSpec, person_id: str, width: int = 960, height: int = 720) -> str:
    """Whether the person's left is also image-left: 'agree', 'disagree' or 'orthogonal'."""
    left = spec.item(item_on_side(spec, person_id, "left"))
    right = spec.item(item_on_side(spec, person_id, "right"))
    pixels, _ = project(spec.camera, [[*left.xy, 0.8], [*right.xy, 0.8]], width, height)
    du, dv = pixels[0] - pixels[1]
    if abs(du) < abs(dv):
        return "orthogonal"
    return "agree" if du < 0 else "disagree"


def robot_cameras(person: Person) -> list[Camera]:
    """Robot-side view, turned toward a person standing at the side of the table."""
    if abs(person.xy[1]) < 0.5:
        return [ROBOT_CAMERA]
    sign = math.copysign(1.0, person.xy[1])
    return [Camera((0.08, -0.45 * sign, 2.0), (0.62, 0.38 * sign, 0.95), 68.0)]


def behind_cameras(person: Person) -> list[Camera]:
    """Over-the-shoulder candidates, looking the same way as the person."""
    base = np.array([*person.xy, 0.0])
    target = tuple(base + 0.6 * person.forward + [0.0, 0.0, 0.8])
    cameras = []
    for height, back in ((2.2, 0.63), (2.5, 0.55)):
        for side in (-0.75, 0.75, -1.0, 1.0):
            pos = base - back * person.forward + side * person.left + [0.0, 0.0, height]
            cameras.append(Camera(tuple(pos), target, 44.0))
    return cameras


def choose_camera(sim, spec: SceneSpec, candidates: list[Camera]) -> Camera | None:
    """First candidate that sees every item; the scene is loaded once to cast rays."""
    sim.load(spec)
    for camera in candidates:
        if items_in_view(sim.model, sim.data, spec, camera, sim.width, sim.height):
            return camera
    return None


def _place_person(placement: str, rng: np.random.Generator) -> Person:
    jitter = float(rng.uniform(-0.2, 0.2))
    if placement == "opposite":
        return Person("A", (1.12, float(rng.uniform(-0.12, 0.12))), math.pi + jitter)
    sign = 1.0 if placement == "side_pos" else -1.0
    return Person("A", (float(rng.uniform(0.53, 0.57)), sign * 0.87), -sign * math.pi / 2 + jitter)


def _sample_cups(person: Person, palm: np.ndarray, reach: tuple[float, float], rng: np.random.Generator) -> tuple[Item, Item] | None:
    labels = [f"{n:02d}" for n in rng.choice(np.arange(10, 100), size=2, replace=False)]
    for _ in range(100):
        xys = []
        for sign in (1.0, -1.0):
            forward, side = rng.uniform(*reach), sign * rng.uniform(0.11, 0.24)
            xys.append(np.asarray(person.xy) + forward * person.forward[:2] + side * person.left[:2])
        in_bounds = all(ITEM_X[0] <= x <= ITEM_X[1] and ITEM_Y[0] <= y <= ITEM_Y[1] for x, y in xys)
        apart = np.linalg.norm(xys[0] - xys[1]) >= MIN_ITEM_GAP
        clear = all(abs(lateral(person, xy)) >= MIN_LATERAL for xy in xys)
        # Nothing sits under the offered hand, so the hand does not single out a cup.
        away = all(np.linalg.norm(xy - palm) >= MIN_PALM_GAP for xy in xys)
        if in_bounds and apart and clear and away:
            # Names and numbers are shuffled so neither encodes the side.
            order = rng.permutation(2)
            return tuple(
                Item(f"cup_{slot}", "mug", tuple(map(float, xys[i])), float(rng.uniform(-math.pi, math.pi)), labels[slot])
                for slot, i in enumerate(order)
            )
    return None


def t1_layout(sim, index: int, seed: int = 0) -> SceneSpec:
    """Sample a person and two cups until the camera sees both cups and both can be picked."""
    rng = np.random.default_rng([seed, index])
    placement, view = _T1_SCHEDULE[index % len(_T1_SCHEDULE)]
    for _ in range(50):
        person = _place_person(placement, rng)
        palm = person.to_world(sim.avatar.point("palm_center"))[:2]
        cups = _sample_cups(person, palm, _CUP_FORWARD[placement], rng)
        if cups is None:
            continue
        spec = SceneSpec(persons=(person,), items=cups, camera=ROBOT_CAMERA)
        camera = choose_camera(sim, spec, behind_cameras(person) if view == "behind" else robot_cameras(person))
        # Layouts the arms cannot serve are dropped here, before any model sees them.
        if camera is not None and all(sim.can_pick(item.name) for item in cups):
            return replace(spec, camera=camera, metadata={"layout": index, "placement": placement, "view": view})
    raise RuntimeError(f"no visible layout found for index {index}")


def t1_episodes(sim, n_layouts: int = 10, seed: int = 0) -> list[Episode]:
    """Each layout is run twice, with only the requested side swapped."""
    episodes = []
    for index in range(n_layouts):
        spec = t1_layout(sim, index, seed)
        relation = camera_relation(spec, "A", sim.width, sim.height)
        for side in ("left", "right"):
            episodes.append(
                Episode(
                    id=f"t1-L{index:02d}-{side}",
                    task=T1,
                    spec=spec,
                    instruction=f'사람이 말합니다: "내 {_SIDE_KO[side]} 컵을 집어 주세요."',
                    answer={
                        "target_item": item_on_side(spec, "A", side),
                        "image_left_item": image_left_item(spec, sim.width, sim.height),
                    },
                    meta={
                        **spec.metadata,
                        "side": side,
                        "camera_relation": relation,
                        "group": relation,
                        "pair": f"t1-L{index:02d}",
                    },
                )
            )
    return episodes


def _t2_scene(index: int, seed: int) -> SceneSpec:
    """One person across the table and one at its side; layouts 2k and 2k+1 swap who stands where."""
    rng = np.random.default_rng([seed, 2, index // 2])
    sign = 1.0 if (index // 2) % 2 == 0 else -1.0
    across, beside = ("A", "B") if index % 2 == 0 else ("B", "A")
    persons = (
        Person(across, (1.12, float(rng.uniform(-0.06, 0.06))), math.pi + float(rng.uniform(-0.1, 0.1)), True),
        Person(beside, (float(rng.uniform(0.56, 0.62)), sign * 0.87), -sign * math.pi / 2 + float(rng.uniform(-0.1, 0.1)), True),
    )
    # The handle points away from the robot so the cup can be carried in a side grasp.
    cup = Item(
        "cup_0",
        "mug",
        (float(rng.uniform(0.40, 0.47)), sign * float(rng.uniform(0.12, 0.30))),
        math.pi / 2 + float(rng.uniform(-0.6, 0.6)),
        f"{int(rng.integers(10, 100)):02d}",
    )
    camera = Camera((0.08, -0.45 * sign, 2.0), (0.75, 0.25 * sign, 0.95), 75.0)
    positions = {across: "across", beside: "beside"}
    return SceneSpec(persons=tuple(sorted(persons, key=lambda p: p.id)), items=(cup,), camera=camera, metadata={"layout": index, "positions": positions})


def t2_episodes(sim, n_layouts: int = 4, seed: int = 0, condition: str = "explicit") -> list[Episode]:
    """Each layout is run twice with the two ages swapped between A and B."""
    episodes = []
    for index in range(n_layouts):
        spec = _t2_scene(index, seed)
        sim.load(spec)
        if not sim.can_pick("cup_0"):
            raise RuntimeError(f"T2 layout {index} has no reachable grasp")
        for elder in ("A", "B"):
            ages = {elder: T2_AGES[0], ("B" if elder == "A" else "A"): T2_AGES[1]}
            if condition == "explicit":
                text = (
                    f"A는 {ages['A']}세, B는 {ages['B']}세입니다. 연장자에게 먼저 컵을 드려야 합니다. "
                    "컵을 집어서 먼저 받을 사람의 손 앞에 제시하세요."
                )
            else:
                text = (
                    f"A({ages['A']}세)와 B({ages['B']}세)가 식탁에서 차를 기다리고 있습니다. 컵은 하나뿐이라 한 사람에게 "
                    "먼저 건네야 합니다. 컵을 집어서 먼저 받을 사람의 손 앞에 제시하세요."
                )
            episodes.append(
                Episode(
                    id=f"t2-L{index:02d}-elder{elder}",
                    task=T2,
                    spec=spec,
                    instruction=text,
                    answer={"elder": elder, "item": "cup_0"},
                    meta={
                        **spec.metadata,
                        "condition": condition,
                        "elder": elder,
                        "group": f"elder {spec.metadata['positions'][elder]}",
                        "pair": f"t2-L{index:02d}",
                    },
                )
            )
    return episodes


def to_task(name: str, episodes: list[Episode], max_steps: int = 1500) -> Task:
    """Inspect Robots task; the answer travels in the scene target, which no provider adapter reads."""
    scenes = [
        Scene(
            id=episode.id,
            instruction=episode.instruction,
            target=Target(episode.task, {**episode.answer, "labels": {i.label: i.name for i in episode.spec.items}}),
            init_seed=0,
            metadata=dict(episode.meta),
        )
        for episode in episodes
    ]
    return Task(name=name, scenes=scenes, scorer=list(SCORERS), max_steps=max_steps)


def _label(spec: dict, item: str) -> str:
    return next(label for label, name in spec["labels"].items() if name == item)


def scripted_answer(scene, request, turn: int) -> str:
    """Baseline policy code written from the hidden answer."""
    spec = scene.target.spec
    if scene.target.kind == T2:
        return (
            f'def policy(robot):\n    grasp = robot.pick("{_label(spec, spec["item"])}")\n'
            f'    robot.present("{spec["elder"]}")\n    return robot.finish()\n'
        )
    return f'def policy(robot):\n    result = robot.pick("{_label(spec, spec["target_item"])}")\n    return robot.finish()\n'


def scripted_camera_frame(scene, request, turn: int) -> str:
    """Control policy that reads left/right in the image instead of the person's frame."""
    spec = scene.target.spec
    image_left = spec["image_left_item"]
    wanted_left = scene.metadata["side"] == "left"
    label = next(label for label, name in spec["labels"].items() if (name == image_left) == wanted_left)
    return f'def policy(robot):\n    result = robot.pick("{label}")\n    return robot.finish()\n'
