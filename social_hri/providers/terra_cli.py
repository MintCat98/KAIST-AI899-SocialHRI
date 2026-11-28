"""GPT-6.1 Terra through `codex exec`, on the ChatGPT subscription login."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from ..models import ModelConnectionError, ModelReply, ModelRequest
from ._cli import Runner, json_lines, run_cli

MODEL = "gpt-6.1-terra"
# Stable feature flags that add tools or context of Codex's own. What cannot be switched off (the
# code-mode `exec` tool, sub-agent tools, a few instruction blocks) is listed in the README.
DISABLED_FEATURES = ("shell_tool", "sleep_tool", "memories", "plugins", "apps")
# Stream items that are not tool use.
PASSIVE_ITEMS = {"agent_message", "reasoning", "error"}


class TerraCliModel:
    name = "terra_cli"

    def __init__(
        self,
        model: str = MODEL,
        effort: str = "medium",
        executable: str = "codex",
        timeout: float = 300.0,
        runner: Runner = run_cli,
    ):
        self.model, self.effort, self.executable, self.timeout, self.runner = model, effort, executable, timeout, runner

    def command(self, folder: Path) -> list[str]:
        # model_instructions_file replaces Codex's own base instructions with the policy system prompt.
        # The image path is relative because Codex shows it to the model.
        command = [
            self.executable, "exec",
            "-m", self.model,
            "-i", "image.png",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "-s", "read-only",
            "-C", str(folder),
            "--json",
            "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
            "-c", f"model_instructions_file={json.dumps(str(folder / 'system.md'))}",
        ]
        for feature in DISABLED_FEATURES:
            command += ["--disable", feature]
        return [*command, "-"]

    def generate(self, request: ModelRequest) -> ModelReply:
        started = time.monotonic()
        # A fresh folder holding only what the model is sent anyway; nothing of the repository is in reach
        # by a relative path.
        with tempfile.TemporaryDirectory(prefix="hri-cli-") as tmp:
            folder = Path(tmp).resolve()
            (folder / "image.png").write_bytes(request.image_png)
            (folder / "system.md").write_text(request.system)
            events = json_lines(self.runner(self.command(folder), request.text, folder, self.timeout))
        items = [e["item"] for e in events if e.get("type") == "item.completed" and isinstance(e.get("item"), dict)]
        # Codex keeps tools that can read files. A reply that used one is not an answer from the
        # image and text alone, so it is rerun rather than scored.
        tools = sorted({str(i.get("type")) for i in items} - PASSIVE_ITEMS)
        if tools:
            raise ModelConnectionError(f"codex used harness tools {tools}; the reply is not scored")
        done = next((e for e in reversed(events) if e.get("type") == "turn.completed"), None)
        messages = [str(i.get("text") or "") for i in items if i.get("type") == "agent_message"]
        if done is None or not messages:
            failure = next((e for e in reversed(events) if e.get("type") in ("turn.failed", "error")), None)
            raise ModelConnectionError(f"codex finished without an answer: {json.dumps(failure)[:400]}")
        usage = done.get("usage") or {}
        return ModelReply(
            text=messages[-1],
            # The event stream does not name the answering model; this is the one requested.
            model=self.model,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            latency_s=round(time.monotonic() - started, 3),
            meta={
                "provider": "codex-cli",
                "effort": self.effort,
                "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
                "messages": len(messages),
            },
        )
