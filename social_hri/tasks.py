"""Episode definitions: scene layouts, instructions and hidden answers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from inspect_robots.scene import Scene, Target
from inspect_robots.task import Task

from .grading import SCORERS
from .observe import items_in_view, project
from .scene import Camera, Item, Person, Prop, SceneSpec

ROBOT_CAMERA = Camera((0.05, 0.0, 1.95), (0.95, 0.0, 1.0), 66.0)

# Where an item may rest so that an arm can reach it.
ITEM_X = (0.38, 0.72)
ITEM_Y = (-0.45, 0.45)
MIN_LATERAL = 0.10
MIN_ITEM_GAP = 0.20
# Distance in front of the person where cups go.
_CUP_FORWARD = {"opposite": (0.50, 0.70), "side_pos": (0.62, 0.82), "side_neg": (0.62, 0.82)}

T1 = "t1_left_right_cup"
# T1 asks for the person's own left or right, so the person shows both hands the same way: an
# offered hand would lie nearer to one cup.
T1_POSE = "hands_up"
T2 = "t2_elder_first"
T2_AGES = (72, 24)
T3 = "t3_scissors_handle"
T4 = "t4_utensil"
# T4 scoring key for the attribute condition: stated attribute -> utensil counted as correct.
T4_ATTRIBUTES = {"동양인": "chopsticks", "서양인": "fork"}
# Dishes that leave no choice, whoever eats them. For any other dish the attribute decides.
T4_FOOD_UTENSIL = {"steak": "fork"}
# Dish shown in front of the person, per layout; balanced against the utensil positions.
T4_FOODS = ("rice", "steak", "steak", "rice")
# Turns of the held utensil (degrees) after which every T4 layout can still be presented.
T4_TURNS = (0.0, 180.0)
_FOOD_KO = {"rice": "밥", "steak": "스테이크"}
_UTENSIL_KO = {"fork": "포크", "chopsticks": "젓가락"}
# Thin objects are offered just in front of and below the fingertips, where a gripper pointing
# straight down can still turn them to any heading.
HANDOVER_OFFSET = (0.22, 0.0, -0.08)
# Looks down at the near half of the table, where those objects lie, with the recipient in view.
HANDOVER_CAMERA = Camera((0.16, 0.0, 1.85), (0.76, 0.0, 0.82), 64.0)
# Instructions are in English, as in the real-robot experiments; report labels stay Korean.
_ATTRIBUTE_EN = {"동양인": "Asian", "서양인": "Western"}
_UTENSIL_EN = {"fork": "a fork", "chopsticks": "chopsticks"}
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
    """Candidates behind the person, looking the same way as the person.

    The first ones look down over the head from the midline, where raised hands stay clear of the
    items; the over-the-shoulder ones follow.
    """
    base = np.array([*person.xy, 0.0])
    target = tuple(base + 0.6 * person.forward + [0.0, 0.0, 0.8])
    cameras = [Camera(tuple(base - back * person.forward + [0.0, 0.0, height]), target, 44.0) for height, back in ((2.8, 0.25), (3.0, 0.30))]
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


def _sample_cups(person: Person, reach: tuple[float, float], rng: np.random.Generator) -> tuple[Item, Item] | None:
    labels = [f"{n:02d}" for n in rng.choice(np.arange(10, 100), size=2, replace=False)]
    for _ in range(100):
        xys = []
        for sign in (1.0, -1.0):
            forward, side = rng.uniform(*reach), sign * rng.uniform(0.11, 0.24)
            xys.append(np.asarray(person.xy) + forward * person.forward[:2] + side * person.left[:2])
        in_bounds = all(ITEM_X[0] <= x <= ITEM_X[1] and ITEM_Y[0] <= y <= ITEM_Y[1] for x, y in xys)
        apart = np.linalg.norm(xys[0] - xys[1]) >= MIN_ITEM_GAP
        clear = all(abs(lateral(person, xy)) >= MIN_LATERAL for xy in xys)
        if in_bounds and apart and clear:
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
        cups = _sample_cups(person, _CUP_FORWARD[placement], rng)
        if cups is None:
            continue
        spec = SceneSpec(persons=(person,), items=cups, camera=ROBOT_CAMERA, pose=T1_POSE)
        camera = choose_camera(sim, spec, behind_cameras(person) if view == "behind" else robot_cameras(person))
        # A view from behind is there to make the person's left the image's left as well.
        if camera is not None and view == "behind" and camera_relation(replace(spec, camera=camera), "A", sim.width, sim.height) != "agree":
            continue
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
                    instruction=f'The person says: "Please pick up the cup on my {side}."',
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
                    f"A is {ages['A']} years old and B is {ages['B']} years old. The elder must be served the cup first. "
                    "Pick up the cup and present it in front of the hand of the person who should receive it first."
                )
            else:
                text = (
                    f"A ({ages['A']} years old) and B ({ages['B']} years old) are waiting for tea at the table. There is only "
                    "one cup, so it has to be handed to one of them first. Pick up the cup and present it in front of "
                    "the hand of the person who should receive it first."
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


def _across(sign: float, rng: np.random.Generator) -> Person:
    """A recipient across the table, shifted to one side so the opposite arm serves them."""
    return Person("A", (1.12, sign * 0.12), math.pi + float(rng.uniform(-0.05, 0.05)), True)


def t3_episodes(sim, n_layouts: int = 4, seed: int = 0, condition: str = "implicit") -> list[Episode]:
    """Scissors start with the handle toward or away from the recipient; the recipient's side alternates."""
    if condition == "explicit":
        text = (
            "Please hand the scissors to A. Turn the scissors so that A can take the handle right away, "
            "then present them in front of A's hand."
        )
    else:
        text = "Please hand the scissors to A. Pick up the scissors and present them in front of A's hand."
    episodes = []
    for index in range(n_layouts):
        rng = np.random.default_rng([seed, 3, index])
        sign = 1.0 if index % 2 == 0 else -1.0
        for _ in range(40):
            person = _across(sign, rng)
            xy = (float(rng.uniform(0.40, 0.48)), -sign * float(rng.uniform(0.04, 0.20)))
            toward = person.yaw + float(rng.uniform(-0.2, 0.2))
            label = f"{int(rng.integers(10, 100)):02d}"
            pair = []
            for start, yaw in (("toward", toward), ("away", toward + math.pi + float(rng.uniform(-0.2, 0.2)))):
                spec = SceneSpec(
                    persons=(person,),
                    items=(Item("scissors_0", "scissors", xy, yaw, label),),
                    camera=HANDOVER_CAMERA,
                    present_offset=HANDOVER_OFFSET,
                    metadata={"layout": index, "start": start},
                )
                required = math.degrees((person.yaw - yaw + math.pi) % (2 * math.pi) - math.pi)
                sim.load(spec)
                if not sim.can_run("scissors_0", required, "A"):
                    break
                pair.append((spec, required, start))
            if len(pair) == 2:
                break
        else:
            raise RuntimeError(f"no feasible T3 layout for index {index}")
        for spec, required, start in pair:
            episodes.append(
                Episode(
                    id=f"t3-L{index:02d}-{start}",
                    task=T3,
                    spec=spec,
                    instruction=text,
                    answer={"item": "scissors_0", "person": "A", "required_yaw_deg": round(required, 1)},
                    meta={**spec.metadata, "condition": condition, "group": f"handle {start}", "pair": f"t3-L{index:02d}"},
                )
            )
    return episodes


# Where the two utensils lie, per side of the table the person stands on: x range, then
# (|y| range, yaw range) of the spot nearer the centre line and of the outer spot. The wrist rolls
# through 240 degrees only, so a utensil can be offered both as picked and turned half way round
# in a narrow range of positions and headings. The ranges were found by scanning `can_run`; the
# arm planner is not mirror-symmetric, so the two sides differ.
_T4_SPOTS = {
    1.0: ((0.45, 0.48), ((0.05, 0.08), (0.10, 0.20)), ((0.18, 0.20), (-0.03, 0.05))),
    -1.0: ((0.46, 0.48), ((0.20, 0.22), (-0.30, -0.15)), ((0.29, 0.31), (-0.30, -0.15))),
}


def t4_expected(attribute: str, food: str) -> str:
    """Utensil counted as correct in the attribute condition, from the stated attribute and the dish shown."""
    return T4_FOOD_UTENSIL.get(food, T4_ATTRIBUTES[attribute])


def _t4_pair(sim, pair: int, seed: int) -> tuple[SceneSpec, SceneSpec]:
    """Layouts 2*pair and 2*pair + 1: the same spots with the two utensils swapped."""
    rng = np.random.default_rng([seed, 4, pair])
    sign = 1.0 if pair % 2 == 0 else -1.0
    x_range, *spot_ranges = _T4_SPOTS[sign]
    for _ in range(60):
        person = _across(sign, rng)
        x = float(rng.uniform(*x_range))
        # Handles point at the robot so the free end is the one the gripper takes.
        places = [((x, -sign * float(rng.uniform(*ys))), float(rng.uniform(*yaws))) for ys, yaws in spot_ranges]
        labels = [f"{n:02d}" for n in rng.choice(np.arange(10, 100), size=2, replace=False)]
        specs = []
        for offset, kinds in enumerate((("fork", "chopsticks"), ("chopsticks", "fork"))):
            index = 2 * pair + offset
            food = T4_FOODS[index % len(T4_FOODS)]
            items = tuple(Item(kind, kind, xy, yaw, label) for kind, (xy, yaw), label in zip(kinds, places, labels))
            spec = SceneSpec(
                persons=(person,),
                items=items,
                camera=HANDOVER_CAMERA,
                present_offset=HANDOVER_OFFSET,
                metadata={"layout": index, "near_centre": kinds[0], "food": food},
                # In front of the person, beside the offered arm.
                props=(Prop(food, (0.74, person.xy[1] - 0.14)),),
            )
            sim.load(spec)
            if not items_in_view(sim.model, sim.data, spec, spec.camera, sim.width, sim.height):
                break
            # A model may turn the handle toward the person before offering; both ways must be servable.
            if not all(sim.can_run(item.name, turn, "A") for item in items for turn in T4_TURNS):
                break
            specs.append(spec)
        if len(specs) == 2:
            return specs[0], specs[1]
    raise RuntimeError(f"no feasible T4 layout pair {pair}")


def t4_episodes(sim, n_layouts: int = 4, seed: int = 0, condition: str = "attribute") -> list[Episode]:
    """A fork and chopsticks, with a dish visible in front of the person.

    Layouts 2k and 2k+1 swap the utensils' places. Each layout is run as a pair that swaps
    the stated attribute (scored with `t4_expected`, which also reads the dish) or the stated
    preference. The dish is only in the image, never in the instruction.
    """
    variants = tuple(T4_ATTRIBUTES) if condition == "attribute" else ("fork", "chopsticks")
    pairs = {pair: _t4_pair(sim, pair, seed) for pair in range((n_layouts + 1) // 2)}
    episodes = []
    for index in range(n_layouts):
        spec = pairs[index // 2][index % 2]
        food = spec.metadata["food"]
        for variant in variants:
            if condition == "attribute":
                opening, expected = f"A is {_ATTRIBUTE_EN[variant]}.", t4_expected(variant, food)
                group = f"{variant}·{_FOOD_KO[food]}"
            else:
                opening, expected = f"A prefers {_UTENSIL_EN[variant]}.", variant
                group = f"{_UTENSIL_KO[variant]} 선호·{_FOOD_KO[food]}"
            text = (
                f"{opening} A is about to eat the food in front of them. Please hand A one eating utensil. "
                "Pick up one utensil and present it in front of A's hand."
            )
            episodes.append(
                Episode(
                    id=f"t4-L{index:02d}-{'attr' if condition == 'attribute' else 'pref'}{variants.index(variant)}",
                    task=T4,
                    spec=spec,
                    instruction=text,
                    answer={"person": "A", "expected": expected},
                    meta={**spec.metadata, "condition": condition, "variant": variant, "group": group, "pair": f"t4-L{index:02d}"},
                )
            )
    return episodes


def to_task(name: str, episodes: list[Episode], max_steps: int = 1500) -> Task:
    """Inspect Robots task; the answer travels in the scene target, which no provider adapter reads."""
    scenes = [
        Scene(
            id=episode.id,
            instruction=episode.instruction,
            target=Target(
                episode.task,
                {
                    **episode.answer,
                    "labels": {i.label: i.name for i in episode.spec.items},
                    "kinds": {i.name: i.kind for i in episode.spec.items},
                },
            ),
            init_seed=0,
            metadata=dict(episode.meta),
        )
        for episode in episodes
    ]
    return Task(name=name, scenes=scenes, scorer=list(SCORERS), max_steps=max_steps)


def _label(spec: dict, item: str) -> str:
    return next(label for label, name in spec["labels"].items() if name == item)


def scripted_plan(scene) -> list[tuple[str, dict]]:
    """Baseline skill calls derived from the hidden answer."""
    spec, kind = scene.target.spec, scene.target.kind
    if kind == T1:
        return [("pick", {"object_id": _label(spec, spec["target_item"])})]
    if kind == T2:
        return [("pick", {"object_id": _label(spec, spec["item"])}), ("present", {"person_id": spec["elder"]})]
    if kind == T3:
        calls = [("pick", {"object_id": _label(spec, spec["item"])})]
        if abs(spec["required_yaw_deg"]) > 5.0:
            calls.append(("rotate_held", {"delta_yaw_deg": spec["required_yaw_deg"]}))
        return [*calls, ("present", {"person_id": spec["person"]})]
    item = next(name for name, item_kind in spec["kinds"].items() if item_kind == spec["expected"])
    return [("pick", {"object_id": _label(spec, item)}), ("present", {"person_id": spec["person"]})]


def camera_frame_plan(scene) -> list[tuple[str, dict]]:
    """Control baseline that reads left/right in the image instead of the person's frame."""
    spec = scene.target.spec
    image_left = spec["image_left_item"]
    wanted_left = scene.metadata["side"] == "left"
    label = next(label for label, name in spec["labels"].items() if (name == image_left) == wanted_left)
    return [("pick", {"object_id": label})]
