"""Model adapters: the same request is converted to each provider's message format."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


class ModelConnectionError(Exception):
    """Transport/API failure; kept apart from model mistakes so the episode can be retried."""


@dataclass(frozen=True)
class ModelRequest:
    system: str
    text: str
    image_png: bytes
    camera: str


@dataclass(frozen=True)
class ModelReply:
    text: str
    model: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    meta: dict = field(default_factory=dict)


class Model(Protocol):
    """Provider adapters implement only this; they never receive the scene or its target."""

    name: str

    def generate(self, request: ModelRequest) -> ModelReply: ...


class Guarded:
    """Stops calling a model after repeated transport failures, such as an exhausted usage limit."""

    def __init__(self, model: Model, limit: int = 3):
        self.model, self.name, self.limit, self.failures = model, model.name, limit, 0

    @property
    def tripped(self) -> bool:
        return self.failures >= self.limit

    def generate(self, request: ModelRequest) -> ModelReply:
        if self.tripped:
            raise ModelConnectionError(f"not called: the previous {self.limit} calls failed")
        try:
            reply = self.model.generate(request)
        except ModelConnectionError:
            self.failures += 1
            raise
        self.failures = 0
        return reply


class ScriptedModel:
    """Internal baseline: writes policy code from the hidden scene target (never used for a real model)."""

    # Only stand-in models flagged like this are handed the scene.
    privileged = True

    def __init__(self, script: Callable[[object, ModelRequest, int], str], name: str = "scripted"):
        self.name = name
        self._script = script
        self._scene = None
        self._turn = 0

    def start_episode(self, scene) -> None:
        self._scene, self._turn = scene, 0

    def generate(self, request: ModelRequest) -> ModelReply:
        text = self._script(self._scene, request, self._turn)
        self._turn += 1
        return ModelReply(text=text, model=self.name, latency_s=0.0)


class ReplayModel:
    """Replays stored replies per scene id, to exercise the pipeline without an API."""

    privileged = True

    def __init__(self, replies: dict[str, list[str]], name: str = "replay"):
        self.name = name
        self._replies = replies
        self._queue: list[str] = []

    def start_episode(self, scene) -> None:
        self._queue = list(self._replies.get(scene.id, []))

    def generate(self, request: ModelRequest) -> ModelReply:
        if not self._queue:
            raise ModelConnectionError("no stored reply left for this episode")
        return ModelReply(text=self._queue.pop(0), model=self.name, latency_s=0.0)
