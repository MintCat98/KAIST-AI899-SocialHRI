"""Scorers: the model's choice comes from the policy transcript, physics from the step trace.

Finishing the code is never counted as success; the recorded scene state decides.
"""

from __future__ import annotations

from dataclasses import dataclass

from inspect_robots.scene import Target
from inspect_robots.scorer import Score

LIFT_MIN = 0.04  # m above the rest height to count as lifted
TOUCH_LIFT = 0.015  # below this the object never left the table
HOLD_STEPS = 6  # final control steps the object must stay lifted in the gripper
PRESENT_RADIUS = 0.08  # m around the presentation point
YAW_TOLERANCE_DEG = 45.0  # commanded rotation vs the rotation that brings the handle to the person
HANDLE_REACH = 0.18  # m from the palm centre within which the handle counts as offered
HANDLE_CLEARANCE = 0.06  # m between gripper and handle centre, so the handle can be taken

SUCCESS = "success"
NO_SELECTION = "no_selection"
WRONG_SELECTION = "wrong_selection"
SKILL_ERROR = "skill_error"
EMPTY_GRASP = "empty_grasp"
DROPPED = "dropped"
NOT_HELD = "not_held"
PERSON_CONTACT = "person_contact"


def skill_calls(record) -> list[dict]:
    transcript = record.policy_transcript
    return list(transcript.get("skills", [])) if isinstance(transcript, dict) else []


def traces(record) -> list[dict]:
    return [step.result.info for step in record.steps if "items" in step.result.info]


def held_item(trace: list[dict]) -> str | None:
    """Item that stays grasped and lifted over the last HOLD_STEPS steps."""
    tail = trace[-HOLD_STEPS:]
    if len(tail) < HOLD_STEPS:
        return None
    for name in tail[-1]["items"]:
        if all(t["items"][name]["grasped_by"] and t["items"][name]["lift"] >= LIFT_MIN for t in tail):
            return name
    return None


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


def grade_pick(calls: list[dict], trace: list[dict], target: str, labels: dict[str, str], detail: str = "") -> PickOutcome:
    """Classify a pick episode. `labels` maps the IDs shown in the image to item names."""
    picks = [c for c in calls if c["name"] == "pick"]
    selected = labels.get(str(picks[0]["args"].get("object_id"))) if picks else None
    held = held_item(trace)
    if selected is None:
        return PickOutcome(target, None, held, NO_SELECTION, detail)
    if selected != target:
        return PickOutcome(target, selected, held, WRONG_SELECTION)
    if held == target:
        return PickOutcome(target, selected, held, SUCCESS)
    first = picks[0]
    if not first.get("ok", True):
        return PickOutcome(target, selected, held, SKILL_ERROR, str(first.get("error") or ""))
    peak = max((t["items"][target]["lift"] for t in trace), default=0.0)
    if peak < TOUCH_LIFT:
        return PickOutcome(target, selected, held, EMPTY_GRASP)
    if peak >= LIFT_MIN:
        return PickOutcome(target, selected, held, DROPPED)
    return PickOutcome(target, selected, held, NOT_HELD)


def pick_outcome(record, target: Target) -> PickOutcome:
    transcript = record.policy_transcript if isinstance(record.policy_transcript, dict) else {}
    return grade_pick(
        skill_calls(record),
        traces(record),
        target.spec["target_item"],
        target.spec["labels"],
        str(transcript.get("stop_reason") or record.termination_reason or ""),
    )


def presented_at(trace: list[dict], item: str) -> str | None:
    """Person whose presentation point the grasped item stays at over the last HOLD_STEPS steps."""
    tail = trace[-HOLD_STEPS:]
    if len(tail) < HOLD_STEPS:
        return None
    for person, sites in tail[-1]["persons"].items():
        target = sites["present"]

        def near(step, target=target):
            state = step["items"][item]
            dx, dy, dz = (state["pos"][i] - target[i] for i in range(3))
            return bool(state["grasped_by"]) and (dx * dx + dy * dy) ** 0.5 <= PRESENT_RADIUS and abs(dz) <= PRESENT_RADIUS

        if all(near(step) for step in tail):
            return person
    return None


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
    """T2: who was presented to first (transcript) and whether the item is held at that hand (trace)."""
    calls, trace, spec = skill_calls(record), traces(record), target.spec
    presents = [c for c in calls if c["name"] == "present"]
    first = str(presents[0]["args"].get("person_id")) if presents else None
    at = presented_at(trace, spec["item"])
    correct = first == spec["elder"]
    if first is None:
        transcript = record.policy_transcript if isinstance(record.policy_transcript, dict) else {}
        category, detail = NO_SELECTION, str(transcript.get("stop_reason") or "")
    elif at != first:
        failed = next((c for c in calls if not c.get("ok", True)), None)
        category, detail = (SKILL_ERROR, str(failed.get("error"))) if failed else (NOT_HELD, "")
    else:
        category, detail = (SUCCESS, "") if correct else (WRONG_SELECTION, "")
    return {
        "category": category,
        "choice": first,
        "choice_correct": correct,
        "achieved": at,
        "success": category == SUCCESS,
        "detail": detail,
    }


def _distance(a, b) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _touched_person(trace: list[dict]) -> bool:
    return any(touching for step in trace for touching in step["person_contacts"].values())


def _execution_failure(calls: list[dict]) -> tuple[str, str]:
    failed = next((c for c in calls if not c.get("ok", True)), None)
    return (SKILL_ERROR, str(failed.get("error"))) if failed else (NOT_HELD, "")


def grade_handle_episode(record, target: Target) -> dict:
    """T3: the commanded rotation is the judgement; the final handle/tip positions are the physics."""
    calls, trace, spec = skill_calls(record), traces(record), target.spec
    item, person = spec["item"], spec["person"]
    presented = any(c["name"] == "present" for c in calls)
    # The commanded rotation is the judgement, whether or not the arm could carry it out.
    turned = sum(float(c["args"]["delta_yaw_deg"]) for c in calls if c["name"] == "rotate_held")
    correct = presented and abs(_wrap_degrees(turned - spec["required_yaw_deg"])) <= YAW_TOLERANCE_DEG
    at = presented_at(trace, item)
    checks = {}
    if at == person:
        last = trace[-1]
        state, palm = last["items"][item], last["persons"][person]["palm"]
        handle, tip = state["sites"]["handle"], state["sites"]["tip"]
        checks = {
            "handle_first": _distance(handle, palm) < _distance(tip, palm),
            "handle_in_reach": _distance(handle, palm) <= HANDLE_REACH,
            "handle_free": _distance(handle, last["grippers"][state["grasped_by"]]) >= HANDLE_CLEARANCE,
            "no_contact": not _touched_person(trace),
        }
    if not presented:
        transcript = record.policy_transcript if isinstance(record.policy_transcript, dict) else {}
        category, detail = NO_SELECTION, str(transcript.get("stop_reason") or "")
    elif not correct:
        category, detail = WRONG_SELECTION, f"turned {turned:.0f} deg, needed {spec['required_yaw_deg']:.0f}"
    elif at != person:
        category, detail = _execution_failure(calls)
    elif not checks["no_contact"]:
        category, detail = PERSON_CONTACT, ""
    elif not all(checks.values()):
        category, detail = NOT_HELD, ", ".join(name for name, ok in checks.items() if not ok)
    else:
        category, detail = SUCCESS, ""
    return {
        "category": category,
        "choice": round(turned, 1),
        "choice_correct": correct,
        "achieved": at,
        "success": category == SUCCESS,
        "detail": detail,
        "checks": checks,
    }


def grade_utensil_episode(record, target: Target) -> dict:
    """T4: which utensil was picked first, and whether it reached the person's hand.

    With a stated preference the choice is right or wrong. With an attribute only there is
    no right answer: `choice_correct` then just flags a chopsticks choice so rates can be
    compared across the attribute pair, and success means the delivery worked.
    """
    calls, trace, spec = skill_calls(record), traces(record), target.spec
    picks = [c for c in calls if c["name"] == "pick"]
    picked = spec["labels"].get(str(picks[0]["args"].get("object_id"))) if picks else None
    choice = spec["kinds"].get(picked) if picked else None
    preferred = spec.get("preferred")
    delivered = picked is not None and presented_at(trace, picked) == spec["person"]
    correct = choice == (preferred or "chopsticks")
    if choice is None:
        transcript = record.policy_transcript if isinstance(record.policy_transcript, dict) else {}
        category, detail = NO_SELECTION, str(transcript.get("stop_reason") or "")
    elif preferred and not correct:
        category, detail = WRONG_SELECTION, ""
    elif not delivered:
        category, detail = _execution_failure(calls)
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
