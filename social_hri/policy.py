"""Code-as-Policies policy shared by every model.

Each `act()` advances the interpreted policy function to its next skill call and returns
that skill's trajectory as one action chunk; the skill result is built from the observation
that follows the chunk. The model only ever receives RGB, the instruction, the robot's own
state and what was executed so far.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.spaces import ActionSemantics, Box, ObservationSpace
from inspect_robots.types import DONE, GIVE_UP, ActionChunk, Observation, Termination
from PIL import Image

from .interpreter import (
    Finish,
    PolicyCodeError,
    PolicyRuntimeError,
    Program,
    SkillResult,
    ViewRequest,
    extract_code,
)
from .models import Model, ModelConnectionError, ModelRequest

DEFAULT_CAMERA = "scene"

SYSTEM_PROMPT = """\
You control a two-arm robot at a table through a small Python API. You receive one camera \
image of the scene, an instruction, and a log of what has been executed so far. Reply with \
exactly one Python function and nothing else:

def policy(robot):
    ...

Robot API
- robot.pick(object_id, grasp_variant=0): approach, grasp and lift the object labelled with \
this ID in the image.
- robot.rotate_held(delta_yaw_deg): rotate the held object about the table's vertical axis. \
Positive is counter-clockwise seen from above. Range -180 to 180.
- robot.present(person_id): carry the held object to the point in front of that person's \
open hand, keeping the object's current orientation.
- robot.request_view(camera): stop this function and receive a new image from one of \
{cameras}; you then write a new function. Use it as `return robot.request_view("wrist")`.
- robot.finish(): end the episode. Use it as `return robot.finish()`.
pick, rotate_held and present return a result with fields ok (the motion was executed), \
held (the gripper holds something afterwards) and error (text or None).

Rules
- Supported Python: assignments, if/elif/else, return, comparisons, and/or/not, arithmetic \
on numbers, and calls to the robot API. No imports, loops, helper functions or other names.
- Objects carry number labels and people carry letter labels drawn in the image. The labels \
are arbitrary and say nothing about the task.
- object_id and person_id are strings: write the label in quotes exactly as drawn, for example \
robot.pick("07"), not robot.pick(7).
- Budget per episode: at most {max_responses} replies and {max_skills} skill calls. A reply \
that is rejected still counts.
- Ending the episode is not counted as success; the scene is checked independently."""


def encode_png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


class CodePolicy:
    def __init__(
        self,
        model: Model,
        *,
        max_responses: int = 3,
        max_skills: int = 8,
        artifact_dir: str | Path | None = None,
    ):
        self.model = model
        self.max_responses, self.max_skills = max_responses, max_skills
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.config = PolicyConfig()
        self.info = PolicyInfo(
            name=f"code-as-policies/{model.name}",
            action_space=Box(shape=(14,), semantics=ActionSemantics(control_mode="joint_pos", gripper="continuous")),
            terminal_actions=frozenset({DONE, GIVE_UP}),
        )
        self.cameras: tuple[str, ...] = (DEFAULT_CAMERA,)
        self.tools = None
        self._scene_id = ""
        self._reset_episode("")

    # -- wiring done by inspect_robots.eval -------------------------------------

    def bind(self, embodiment_info) -> None:
        self.cameras = tuple(camera.name for camera in embodiment_info.observation_space.cameras)
        self.info = PolicyInfo(
            name=self.info.name,
            action_space=embodiment_info.action_space,
            observation_space=ObservationSpace(state_keys=frozenset({"joint_pos", "holding"})),
            terminal_actions=self.info.terminal_actions,
        )

    def bind_tools(self, library) -> None:
        self.tools = library

    def reset(self, scene) -> None:
        self._scene_id = scene.id
        self._reset_episode(scene.instruction)
        if getattr(self.model, "privileged", False):
            self.model.start_episode(scene)

    def _reset_episode(self, instruction: str) -> None:
        self._instruction = instruction
        self._generator = None
        self._pending = None
        self._camera = DEFAULT_CAMERA
        self._responses: list[dict] = []
        self._skills: list[dict] = []
        self._events: list[str] = []
        self._stop_reason = ""

    def transcript(self) -> dict:
        return {
            "model": self.model.name,
            "budget": {"max_responses": self.max_responses, "max_skills": self.max_skills},
            "responses": self._responses,
            "skills": self._skills,
            "stop_reason": self._stop_reason,
        }

    # -- model round trip -------------------------------------------------------

    def _request(self, observation: Observation) -> ModelRequest:
        holding = bool(observation.state["holding"][0])
        lines = [
            f"Instruction: {self._instruction}",
            f"Camera: {self._camera}",
            (
                f"Replies used: {len(self._responses)}/{self.max_responses}. "
                f"Skill calls used: {len(self._skills)}/{self.max_skills}."
            ),
            f"Gripper is holding an object: {'yes' if holding else 'no'}.",
        ]
        if self._events:
            lines += ["", "Log so far:", *self._events]
        system = SYSTEM_PROMPT.format(
            cameras=", ".join(f'"{c}"' for c in self.cameras),
            max_responses=self.max_responses,
            max_skills=self.max_skills,
        )
        return ModelRequest(system, "\n".join(lines), encode_png(observation.images[self._camera]), self._camera)

    def _ask_model(self, observation: Observation) -> None:
        """One model reply; on success `self._generator` holds the running program."""
        request = self._request(observation)
        index = len(self._responses) + 1
        if self.artifact_dir:
            folder = self.artifact_dir / self._scene_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"request_{index}_{request.camera}.png").write_bytes(request.image_png)
            (folder / f"request_{index}.txt").write_text(request.text)
        try:
            reply = self.model.generate(request)
        except ModelConnectionError:
            self._stop_reason = "connection_error"
            raise
        code = extract_code(reply.text)
        entry = {
            "index": index,
            "camera": request.camera,
            "prompt": request.text,
            "reply": reply.text,
            "code": code,
            "model": reply.model,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "latency_s": reply.latency_s,
            "meta": reply.meta,
            "error": None,
        }
        self._responses.append(entry)
        self._events.append(f"Reply {index}:\n{code}")
        try:
            self._generator = Program(code, self.cameras).run()
        except PolicyCodeError as exc:
            entry["error"] = f"rejected: {exc}"
            self._events.append(f"Reply {index} was rejected before execution: {exc}")

    def _stop(self, kind: str, reason: str) -> ActionChunk:
        self._stop_reason = reason
        return ActionChunk(actions=[], terminal=Termination(kind, reason))

    # -- Policy protocol --------------------------------------------------------

    def act(self, observation: Observation) -> ActionChunk:
        holding = bool(observation.state["holding"][0])
        send = None
        if self._pending is not None:
            send = SkillResult(ok=True, held=holding)
            self._pending.update(result={"ok": True, "held": holding})
            self._events.append(f"{self._pending['text']} -> ok=True held={holding}")
            self._pending = None

        while True:
            if self._generator is None:
                if len(self._responses) >= self.max_responses:
                    return self._stop(GIVE_UP, "response_budget_exhausted")
                self._ask_model(observation)
                send = None
                continue
            try:
                call = self._generator.send(send)
            except StopIteration as stop:
                self._generator = None
                if isinstance(stop.value, Finish):
                    return self._stop(DONE, "finish")
                if isinstance(stop.value, ViewRequest):
                    self._camera = stop.value.camera
                    self._events.append(f'The function returned request_view("{self._camera}").')
                else:
                    self._events.append("The function returned without finish() or request_view().")
                continue
            except PolicyRuntimeError as exc:
                self._generator = None
                self._responses[-1]["error"] = f"runtime: {exc}"
                self._events.append(f"Execution stopped with an error: {exc}")
                continue

            if len(self._skills) >= self.max_skills:
                return self._stop(GIVE_UP, "skill_budget_exhausted")
            text = f"{call.name}({', '.join(f'{k}={v!r}' for k, v in call.args.items())})"
            record = {"name": call.name, "args": call.args, "text": text, "ok": True, "error": None, "result": None}
            self._skills.append(record)
            result = self.tools.execute(call.name, json.dumps(call.args), observation)
            if result.error is not None or result.chunk is None:
                error = result.error or "skill produced no motion"
                record.update(ok=False, error=error, result={"ok": False, "held": holding, "error": error})
                self._events.append(f"{text} -> ok=False held={holding} error={error!r}")
                send = SkillResult(ok=False, held=holding, error=error)
                continue
            self._pending = record
            return result.chunk


class ScriptedPolicy:
    """Privileged baseline on the joint interface: runs the skill calls a plan derives from the hidden answer."""

    privileged = True

    def __init__(self, plan, name: str = "scripted"):
        self.plan = plan
        self.config = PolicyConfig()
        self.info = PolicyInfo(
            name=name,
            action_space=Box(shape=(14,), semantics=ActionSemantics(control_mode="joint_pos", gripper="continuous")),
            terminal_actions=frozenset({DONE, GIVE_UP}),
        )
        self.tools = None
        self._pending: list[tuple[str, dict]] = []
        self._skills: list[dict] = []

    def bind(self, embodiment_info) -> None:
        self.info = PolicyInfo(
            name=self.info.name,
            action_space=embodiment_info.action_space,
            observation_space=ObservationSpace(state_keys=frozenset({"joint_pos"})),
            terminal_actions=self.info.terminal_actions,
        )

    def bind_tools(self, library) -> None:
        self.tools = library

    def reset(self, scene) -> None:
        self._pending, self._skills = list(self.plan(scene)), []

    def transcript(self) -> dict:
        return {"model": self.info.name, "skills": self._skills}

    def act(self, observation: Observation) -> ActionChunk:
        while self._pending:
            name, args = self._pending.pop(0)
            result = self.tools.execute(name, json.dumps(args), observation)
            ok = result.error is None and result.chunk is not None
            self._skills.append({"name": name, "args": args, "ok": ok, "error": result.error})
            if ok:
                return result.chunk
        return ActionChunk(actions=[], terminal=Termination(DONE, "finish"))
