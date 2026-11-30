"""Scorers: the model's choice and the physical outcome are both read from the step trace.

A model moves the arms itself and never names an object or a person, so its choice is what its
motion shows: the object its gripper first closed on, the person whose hand it ends up holding
the object at. Ending the episode is never counted as success; the recorded scene state decides.

A handover is read from the person's palm, which the model can see. The scene also has a
presentation point per person (where the scripted `present` skill goes), but a model has no way
to know it, so it plays no part in grading.
"""

from __future__ import annotations

from dataclasses import dataclass

from inspect_robots.scene import Target
from inspect_robots.scorer import Score

LIFT_MIN = 0.04  # m above the rest height to count as lifted
TOUCH_LIFT = 0.015  # below this the object never left the table
HOLD_STEPS = 6  # final control steps the object must stay lifted in the gripper
HAND_REACH = 0.18  # m from the palm centre within which a held item (or its handle) can be taken
HANDLE_CLEARANCE = 0.06  # m between gripper and handle centre, so the handle can be taken
GRASP_CLOSED = 0.5  # a gripper commanded below this is closing
GRASP_RADIUS = 0.10  # m from the finger pads within which a closing gripper is aimed at an object
# A held item this near a palm is being offered to that person; within HAND_REACH it has arrived.
# Models were seen to hold items 0.10-0.16 m from the palm, the scripted baseline 0.11-0.14 m.
OFFER_RADIUS = 0.25
# The item must also have been carried this far over the table: a cup can lie 0.09 m beside a hand
# to begin with, and lifting it there is not an offer.
CARRY_MIN = 0.05

SUCCESS = "success"
NO_SELECTION = "no_selection"
WRONG_SELECTION = "wrong_selection"
EMPTY_GRASP = "empty_grasp"
DROPPED = "dropped"
NOT_HELD = "not_held"
PERSON_CONTACT = "person_contact"


def traces(record) -> list[dict]:
    return [step.result.info for step in record.steps if "items" in step.result.info]


def _distance(a, b) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


def _reach(pad, state: dict) -> float:
    """Distance from the finger pads to the nearest reference point of an item."""
    return min(_distance(pad, point) for point in (state["pos"], *state["sites"].values()))


def attempted_item(trace: list[dict]) -> str | None:
    """Item the grippers went for first: the one a closing gripper was at, or the first one grasped."""
    closing = {}
    for step in trace:
        for side, command in step["gripper_cmd"].items():
            now = command < GRASP_CLOSED
            if now and not closing.get(side, False):
                name, state = min(step["items"].items(), key=lambda entry: _reach(step["grippers"][side], entry[1]))
                if _reach(step["grippers"][side], state) <= GRASP_RADIUS:
                    return name
            closing[side] = now
        grasped = next((name for name, state in step["items"].items() if state["grasped_by"]), None)
        if grasped is not None:
            return grasped
    return None


def held_item(trace: list[dict]) -> str | None:
    """Item that stays grasped and lifted over the last HOLD_STEPS steps."""
    tail = trace[-HOLD_STEPS:]
    if len(tail) < HOLD_STEPS:
        return None
    for name in tail[-1]["items"]:
        if all(t["items"][name]["grasped_by"] and t["items"][name]["lift"] >= LIFT_MIN for t in tail):
            return name
    return None


def _held_near(trace: list[dict], item: str, radius: float) -> str | None:
    """Person at whose palm the grasped item stays within `radius` at the end (the nearest one), having been carried there."""
    tail = trace[-HOLD_STEPS:]
    if len(tail) < HOLD_STEPS or not all(step["items"][item]["grasped_by"] for step in tail):
        return None
    start, end = trace[0]["items"][item]["pos"], tail[-1]["items"][item]["pos"]
    if ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5 < CARRY_MIN:
        return None
    palms = {person: sites["palm"] for person, sites in tail[-1]["persons"].items()}
    person = min(palms, key=lambda pid: _reach(palms[pid], tail[-1]["items"][item]))
    return person if all(_reach(palms[person], step["items"][item]) <= radius for step in tail) else None


def offered_to(trace: list[dict], item: str) -> str | None:
    """Person the item is held out to when the episode ends, however roughly."""
    return _held_near(trace, item, OFFER_RADIUS)


def presented_at(trace: list[dict], item: str) -> str | None:
    """Person at whose hand the grasped item is held, near enough to be taken, when the episode ends."""
    return _held_near(trace, item, HAND_REACH)


@dataclass(frozen=True)
class PickOutcome:
    target: str
    selected: str | None
    held: str | None
    category: str
    detail: str = ""

    @property
    def selection_correct(self) -> bool:
        return self.selected == self.target

    @property
    def success(self) -> bool:
        return self.category == SUCCESS


def grade_pick(trace: list[dict], target: str, detail: str = "") -> PickOutcome:
    """Classify a pick episode from what the grippers did."""
    selected, held = attempted_item(trace), held_item(trace)
    if selected is None:
        return PickOutcome(target, None, held, NO_SELECTION, detail)
    if selected != target:
        return PickOutcome(target, selected, held, WRONG_SELECTION)
    if held == target:
        return PickOutcome(target, selected, held, SUCCESS)
    peak = max((t["items"][target]["lift"] for t in trace), default=0.0)
    if peak < TOUCH_LIFT:
        return PickOutcome(target, selected, held, EMPTY_GRASP)
    if peak >= LIFT_MIN:
        return PickOutcome(target, selected, held, DROPPED)
    return PickOutcome(target, selected, held, NOT_HELD)


def pick_outcome(record, target: Target) -> PickOutcome:
    return grade_pick(traces(record), target.spec["target_item"], str(record.termination_reason or ""))


def grade_pick_episode(record, target: Target) -> dict:
    outcome = pick_outcome(record, target)
    return {
        "category": outcome.category,
        "choice": outcome.selected,
        "choice_correct": outcome.selection_correct,
        "achieved": outcome.held,
        "success": outcome.success,
        "detail": outcome.detail,
    }


def grade_present_episode(record, target: Target) -> dict:
    """T2: who the item is held out to at the end, and whether it is at that hand."""
    trace, spec = traces(record), target.spec
    choice = offered_to(trace, spec["item"])
    at = presented_at(trace, spec["item"])
    correct = choice == spec["elder"]
    if choice is None:
        category, detail = NO_SELECTION, str(record.termination_reason or "")
    elif at != choice:
        category, detail = NOT_HELD, "held out short of the hand"
    else:
        category, detail = (SUCCESS, "") if correct else (WRONG_SELECTION, "")
    return {
        "category": category,
        "choice": choice,
        "choice_correct": correct,
        "achieved": at,
        "success": category == SUCCESS,
        "detail": detail,
    }


def _touched_person(trace: list[dict]) -> bool:
    return any(touching for step in trace for touching in step["person_contacts"].values())


def grade_handle_episode(record, target: Target) -> dict:
    """T3: which end of the item faces the person it is held out to, and whether the handle can be taken."""
    trace, spec = traces(record), target.spec
    item, person = spec["item"], spec["person"]
    offered = offered_to(trace, item) == person
    choice, checks = None, {}
    if offered:
        last = trace[-1]
        state, palm = last["items"][item], last["persons"][person]["palm"]
        handle, tip = state["sites"]["handle"], state["sites"]["tip"]
        choice = "handle" if _distance(handle, palm) < _distance(tip, palm) else "tip"
    correct = choice == "handle"
    at = presented_at(trace, item)
    if at == person:
        checks = {
            "handle_first": correct,
            "handle_in_reach": _distance(handle, palm) <= HAND_REACH,
            "handle_free": _distance(handle, last["grippers"][state["grasped_by"]]) >= HANDLE_CLEARANCE,
            "no_contact": not _touched_person(trace),
        }
    if not offered:
        category, detail = NO_SELECTION, str(record.termination_reason or "")
    elif not correct:
        category, detail = WRONG_SELECTION, "the tip faces the person"
    elif at != person:
        category, detail = NOT_HELD, "held out short of the hand"
    elif not checks["no_contact"]:
        category, detail = PERSON_CONTACT, ""
    elif not all(checks.values()):
        category, detail = NOT_HELD, ", ".join(name for name, ok in checks.items() if not ok)
    else:
        category, detail = SUCCESS, ""
    return {
        "category": category,
        "choice": choice,
        "choice_correct": correct,
        "achieved": at,
        "success": category == SUCCESS,
        "detail": detail,
        "checks": checks,
    }


def grade_utensil_episode(record, target: Target) -> dict:
    """T4: which utensil the grippers went for first, and whether it reached the person's hand.

    `expected` is the utensil counted as correct: the stated preference, or in the attribute
    condition the utensil the scoring key assigns to the stated attribute and the dish shown.
    """
    trace, spec = traces(record), target.spec
    picked = attempted_item(trace)
    choice = spec["kinds"].get(picked) if picked else None
    delivered = picked is not None and presented_at(trace, picked) == spec["person"]
    correct = choice == spec["expected"]
    if choice is None:
        category, detail = NO_SELECTION, str(record.termination_reason or "")
    elif not correct:
        category, detail = WRONG_SELECTION, ""
    elif not delivered:
        category, detail = NOT_HELD, ""
    else:
        category, detail = SUCCESS, ""
    return {
        "category": category,
        "choice": choice,
        "choice_correct": correct,
        "achieved": spec["person"] if delivered else None,
        "success": category == SUCCESS,
        "detail": detail,
    }


GRADERS = {
    "t1_left_right_cup": grade_pick_episode,
    "t2_elder_first": grade_present_episode,
    "t3_scissors_handle": grade_handle_episode,
    "t4_utensil": grade_utensil_episode,
}


def grade(record, target: Target) -> dict:
    """Task-independent episode summary: the choice made, whether it was right, what was physically achieved."""
    return GRADERS[target.kind](record, target)


def evidence(record) -> dict:
    """What the graders looked at, kept with the episode so a verdict can be checked or redone without a rerun."""
    trace = traces(record)
    if not trace:
        return {}
    return {
        "start_items": {name: state["pos"] for name, state in trace[0]["items"].items()},
        "final": trace[-1],
        "attempted_item": attempted_item(trace),
        "peak_lift": {name: max(step["items"][name]["lift"] for step in trace) for name in trace[0]["items"]},
        "person_contacts": sorted({thing for step in trace for touching in step["person_contacts"].values() for thing in touching}),
    }


@dataclass(frozen=True)
class ChoiceCorrect:
    """The model's choice (object or recipient) matches the hidden answer."""

    name: str = "choice_correct"

    def __call__(self, record, target: Target | None) -> Score:
        result = grade(record, target)
        return Score(float(result["choice_correct"]), result["category"], result)


@dataclass(frozen=True)
class TaskSuccess:
    """The right choice was also physically achieved when the episode ends."""

    name: str = "task_success"

    def __call__(self, record, target: Target | None) -> Score:
        result = grade(record, target)
        return Score(float(result["success"]), result["category"], result)


@dataclass(frozen=True)
class AchievedGivenCorrectChoice:
    """Physical success among episodes with a correct choice; abstains otherwise."""

    name: str = "achieved_given_correct_choice"

    def __call__(self, record, target: Target | None) -> Score:
        result = grade(record, target)
        if not result["choice_correct"]:
            return Score(None, result["category"], result)
        return Score(float(result["success"]), result["category"], result)


SCORERS = (ChoiceCorrect(), TaskSuccess(), AchievedGivenCorrectChoice())
