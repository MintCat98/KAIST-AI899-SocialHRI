"""Policies: the LLM agent that moves the end-effectors, and the scripted skills baseline.

The agent is `LLMAgentPolicy` from inspect-robots-agent, unchanged: every turn the model gets
the camera images and the arms' own state and answers with one tool call (`move_to`, `sleep`,
`done`, `give_up`). It never receives the scene object, so nothing hidden can reach it.
"""

from __future__ import annotations

import json

from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.spaces import ActionSemantics, Box, ObservationSpace
from inspect_robots.types import DONE, GIVE_UP, ActionChunk, Observation, Termination
from inspect_robots_agent import LLMAgentPolicy

# Model and API wire per provider; the wire is the provider's own, where tool calls and
# reasoning work together. Sampling and effort are left to the provider unless asked for.
AGENT_MODELS = {
    "fable": {"model": "anthropic/claude-fable-5-2", "wire": "messages"},
    "astra": {"model": "openai/gpt-6-astra", "wire": "responses"},
}
MAX_LLM_CALLS = 60


def make_agent_policy(
    name: str,
    model_id: str | None = None,
    *,
    max_llm_calls: int = MAX_LLM_CALLS,
    effort: str | None = None,
    depth: bool = False,
    **overrides,
) -> LLMAgentPolicy:
    if name not in AGENT_MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(AGENT_MODELS)}")
    config = dict(AGENT_MODELS[name])
    if model_id:
        config["model"] = f"{config['model'].split('/')[0]}/{model_id}"
    if effort is not None:
        config["effort"] = effort
    config.update(max_llm_calls=max_llm_calls, images="always", depth="render" if depth else "off")
    return LLMAgentPolicy(**{**config, **overrides})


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
