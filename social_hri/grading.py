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

SUCCESS = "success"
NO_SELECTION = "no_selection"
WRONG_SELECTION = "wrong_selection"
SKILL_ERROR = "skill_error"
EMPTY_GRASP = "empty_grasp"
DROPPED = "dropped"
NOT_HELD = "not_held"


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


def _metadata(outcome: PickOutcome) -> dict:
    return {"category": outcome.category, "selected": outcome.selected, "held": outcome.held, "detail": outcome.detail}


@dataclass(frozen=True)
class SelectionCorrect:
    """The object named in the first pick call is the hidden target."""

    name: str = "selection_correct"

    def __call__(self, record, target: Target | None) -> Score:
        outcome = pick_outcome(record, target)
        return Score(float(outcome.selection_correct), outcome.category, _metadata(outcome))


@dataclass(frozen=True)
class TaskSuccess:
    """The target is in the gripper and lifted when the episode ends."""

    name: str = "task_success"

    def __call__(self, record, target: Target | None) -> Score:
        outcome = pick_outcome(record, target)
        return Score(float(outcome.success), outcome.category, _metadata(outcome))


@dataclass(frozen=True)
class GraspGivenCorrectSelection:
    """Pick success among episodes with a correct selection; abstains otherwise."""

    name: str = "grasp_given_correct_selection"

    def __call__(self, record, target: Target | None) -> Score:
        outcome = pick_outcome(record, target)
        if not outcome.selection_correct:
            return Score(None, outcome.category, _metadata(outcome))
        return Score(float(outcome.success), outcome.category, _metadata(outcome))


PICK_SCORERS = (SelectionCorrect(), TaskSuccess(), GraspGivenCorrectSelection())
