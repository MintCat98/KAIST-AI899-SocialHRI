"""Claude Opus 5.5 through the Claude Code CLI in print mode, on the subscription login."""

from __future__ import annotations

import base64
import json
import tempfile
import time
from pathlib import Path

from ..models import ModelConnectionError, ModelReply, ModelRequest
from ._cli import Runner, json_lines, run_cli

MODEL = "claude-opus-5-5"


class OpusCliModel:
    name = "opus_cli"

    def __init__(
        self,
        model: str = MODEL,
        effort: str = "medium",
        executable: str = "claude",
        timeout: float = 300.0,
        runner: Runner = run_cli,
    ):
        self.model, self.effort, self.executable, self.timeout, self.runner = model, effort, executable, timeout, runner

    def command(self, system: str) -> list[str]:
        # The system prompt is replaced and every tool, MCP server, settings file and skill is off, so
        # the call is a single model turn. --bare is not usable: it only accepts API-key auth. No
        # --fallback-model either: another model must not answer in a comparison.
        return [
            self.executable, "-p",
            "--model", self.model,
            "--effort", self.effort,
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
        ]

    def generate(self, request: ModelRequest) -> ModelReply:
        image = base64.standard_b64encode(request.image_png).decode("ascii")
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
            {"type": "text", "text": request.text},
        ]
        message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        started = time.monotonic()
        # An empty working directory: nothing to discover (CLAUDE.md) and nothing of the repository in reach.
        with tempfile.TemporaryDirectory(prefix="hri-cli-") as cwd:
            events = json_lines(self.runner(self.command(request.system), message, Path(cwd), self.timeout))
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None:
            raise ModelConnectionError("claude returned no result event")
        if result.get("is_error"):
            raise ModelConnectionError(f"claude: {str(result.get('result'))[:400]}")
        replies = [e["message"] for e in events if e.get("type") == "assistant" and isinstance(e.get("message"), dict)]
        answered_by = sorted({str(m.get("model")) for m in replies})
        if not replies or any(not name.startswith(self.model) for name in answered_by):
            raise ModelConnectionError(f"claude answered with {answered_by}, not {self.model}")
        usage = result.get("usage") or {}
        init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
        return ModelReply(
            text="".join(b.get("text", "") for m in replies for b in m.get("content") or [] if b.get("type") == "text"),
            model=answered_by[0],
            input_tokens=sum(
                usage.get(key) or 0
                for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            ),
            output_tokens=usage.get("output_tokens"),
            latency_s=round(time.monotonic() - started, 3),
            meta={
                "provider": "claude-cli",
                "cli_version": init.get("claude_code_version"),
                "stop_reason": result.get("stop_reason"),
                "effort": self.effort,
                "turns": result.get("num_turns"),
                # The CLI may run a small side call of its own; listed so it stays visible.
                "models_billed": sorted(result.get("modelUsage") or {}),
            },
        )
