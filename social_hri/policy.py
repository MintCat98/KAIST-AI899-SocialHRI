"""Policies: the LLM agent that moves the end-effectors, and the scripted skills baseline.

The agent is `LLMAgentPolicy` from inspect-robots-agent, unchanged: every turn the model gets
the camera images and the arms' own state and answers with one tool call (`move_to`, `sleep`,
`done`, `give_up`). It never receives the scene object, so nothing hidden can reach it.
A model is reached through its provider's API, or through a logged-in subscription CLI that
`cli_bridge` puts behind the same policy.
"""

from __future__ import annotations

import json

from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.spaces import ActionSemantics, Box, ObservationSpace
from inspect_robots.types import DONE, GIVE_UP, ActionChunk, Observation, Termination
from inspect_robots_agent import LLMAgentPolicy

from .cli_bridge import BASE_URL, ClaudeCli, CliTransport, CodexCli

# Model and API wire per provider; the wire is the provider's own, where tool calls and
# reasoning work together. Sampling and effort are left to the provider unless asked for.
AGENT_MODELS = {
    "fable": {"model": "anthropic/claude-fable-5-2", "wire": "messages"},
    "astra": {"model": "openai/gpt-6-astra", "wire": "responses"},
}
# Subscription CLIs: name -> (CLI wrapper, model). No API key is used or needed.
CLI_MODELS = {"opus_cli": (ClaudeCli, "claude-opus-5-5"), "terra_cli": (CodexCli, "gpt-6.1-terra")}
# Both CLIs take a named effort; one fixed level keeps the two runs alike unless another is asked for.
CLI_EFFORT = "medium"
MODELS = (*AGENT_MODELS, *CLI_MODELS)
MAX_LLM_CALLS = 60


def make_agent_policy(
    name: str,
    model_id: str | None = None,
    *,
    max_llm_calls: int = MAX_LLM_CALLS,
    effort: str | None = None,
    depth: bool = False,
    cli_runner=None,
    **overrides,
) -> LLMAgentPolicy:
    """`cli_runner` replaces the subprocess call of a CLI model; `overrides` go to the policy (both for tests)."""
    if name in CLI_MODELS:
        cli, model = CLI_MODELS[name]
        engine = cli(model_id or model, effort or CLI_EFFORT, **({} if cli_runner is None else {"runner": cli_runner}))
        # The policy sees an OpenAI-compatible endpoint; `env={}` keeps every API key away from it.
        config = {"model": engine.model, "wire": "chat", "base_url": BASE_URL, "transport": CliTransport(engine), "env": {}}
    elif name in AGENT_MODELS:
        config = dict(AGENT_MODELS[name])
        if model_id:
            config["model"] = f"{config['model'].split('/')[0]}/{model_id}"
        if effort is not None:
            config["effort"] = effort
    else:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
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
