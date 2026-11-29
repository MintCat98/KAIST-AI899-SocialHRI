"""Lets the agent policy talk to a logged-in subscription CLI instead of an API.

`LLMAgentPolicy` speaks OpenAI chat completions over httpx. `CliTransport` answers each of its
requests with one CLI call (`claude -p` or `codex exec`): the conversation is flattened into a
single prompt with its images in place, the tool definitions go into the system prompt, and the
CLI's structured output is constrained to one tool call, returned as a chat-completions reply.
The policy, its prompts and its tool handling stay untouched.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx

# With one of these set, a CLI bills the metered API key instead of the subscription login.
BILLING_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_", "CODEX_API_KEY")
# The agent's chat client needs a base URL; nothing is ever sent to it.
BASE_URL = "http://subscription-cli.invalid/v1"

Runner = Callable[[Sequence[str], str, Path, float], str]
# A prompt as the model reads it: text and PNG images in order.
Part = tuple[str, str | bytes]

REPLY_RULE = (
    "How to answer: reply with exactly one tool call and nothing else, as the structured output. "
    "`name` is the tool's name. `arguments` is a JSON object holding that tool's arguments, "
    "written as a string."
)


class CliError(Exception):
    """The CLI gave no usable answer; the request counts as failed, not as the model's reply."""


@dataclass(frozen=True)
class CliReply:
    name: str | None
    arguments: str = "{}"
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    meta: dict = field(default_factory=dict)


def subscription_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    return {key: value for key, value in source.items() if not key.startswith(BILLING_ENV_PREFIXES)}


def run_cli(argv: Sequence[str], stdin: str, cwd: Path, timeout: float) -> str:
    """Run one CLI call and return its stdout."""
    try:
        done = subprocess.run(
            list(argv), input=stdin, cwd=cwd, env=subscription_env(), capture_output=True, text=True, timeout=timeout,
            check=False,
        )  # fmt: skip
    except FileNotFoundError as exc:
        raise CliError(f"{argv[0]} is not installed or not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise CliError(f"{argv[0]} gave no answer within {timeout:.0f}s") from exc
    if done.returncode != 0:
        raise CliError(f"{argv[0]} exited with {done.returncode}: {_failure(done.stdout, done.stderr)}")
    return done.stdout


def _failure(stdout: str, stderr: str) -> str:
    # Both CLIs report the API's own message as a JSON event on stdout; stderr is the fallback.
    for event in reversed(json_lines(stdout)):
        for key in ("result", "message"):
            if isinstance(event.get(key), str):
                return event[key][:400]
    return (stderr.strip() or stdout.strip())[-400:]


def json_lines(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


# -- chat request -> prompt ---------------------------------------------------------


def reply_schema(tools: list[dict]) -> dict:
    """Structured-output schema for one tool call. Arguments are a string because strict schemas allow no free-form object."""
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": [tool["function"]["name"] for tool in tools]},
            "arguments": {"type": "string"},
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }


def render_system(messages: list[dict], tools: list[dict]) -> str:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and isinstance(m.get("content"), str))
    lines = ["Tools:"]
    for tool in tools:
        function = tool["function"]
        lines.append(f"- {function['name']}: {function.get('description', '')}")
        lines.append(f"  arguments schema: {json.dumps(function.get('parameters', {}), ensure_ascii=False)}")
    return "\n\n".join([system, "\n".join(lines), REPLY_RULE])


def _image_bytes(part: dict) -> bytes:
    url = part["image_url"]["url"]
    return base64.standard_b64decode(url.partition("base64,")[2])


def render_conversation(messages: list[dict]) -> list[Part]:
    """Everything after the system prompt as one prompt: who said what, with the images where they were."""
    parts: list[Part] = []
    for message in messages:
        role, content = message["role"], message.get("content")
        if role == "system":
            continue
        if role == "tool":
            parts.append(("text", f"[result of your tool call]\n{content}"))
            continue
        if role == "assistant":
            calls = [f"{c['function']['name']} {c['function']['arguments']}" for c in message.get("tool_calls") or []]
            said = [content] if isinstance(content, str) and content else []
            parts.append(("text", "[you]\n" + "\n".join([*said, *(f"tool call: {call}" for call in calls)])))
            continue
        parts.append(("text", "[user]"))
        for part in [{"type": "text", "text": content}] if isinstance(content, str) else content or []:
            if part.get("type") == "image_url":
                parts.append(("image", _image_bytes(part)))
            else:
                parts.append(("text", str(part.get("text", ""))))
    parts.append(("text", "Reply with your next tool call."))
    return parts


# -- the two CLIs -------------------------------------------------------------------


class ClaudeCli:
    """Claude Code in print mode on the subscription login."""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        executable: str = "claude",
        timeout: float = 300.0,
        runner: Runner = run_cli,
    ):
        self.model, self.effort, self.executable, self.timeout, self.runner = model, effort, executable, timeout, runner

    def command(self, system: str, schema: dict) -> list[str]:
        # The system prompt is replaced and every tool, MCP server, settings file and skill is off; what
        # remains is the CLI's own StructuredOutput tool, which carries the answer. --bare is not usable:
        # it only accepts API-key auth. No --fallback-model: another model must not answer in a comparison.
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
            "--json-schema", json.dumps(schema),
        ]  # fmt: skip

    def call(self, system: str, parts: list[Part], schema: dict) -> CliReply:
        content = [
            {"type": "text", "text": value}
            if kind == "text"
            else {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.standard_b64encode(value).decode("ascii")}}
            for kind, value in parts
        ]
        message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        # An empty working directory: nothing to discover (CLAUDE.md) and nothing of the repository in reach.
        with tempfile.TemporaryDirectory(prefix="hri-cli-") as cwd:
            events = json_lines(self.runner(self.command(system, schema), message, Path(cwd), self.timeout))
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None:
            raise CliError("claude returned no result event")
        if result.get("is_error"):
            raise CliError(f"claude: {str(result.get('result'))[:400]}")
        replies = [e["message"] for e in events if e.get("type") == "assistant" and isinstance(e.get("message"), dict)]
        answered_by = sorted({str(m.get("model")) for m in replies})
        if not replies or any(not name.startswith(self.model) for name in answered_by):
            raise CliError(f"claude answered with {answered_by}, not {self.model}")
        usage = result.get("usage") or {}
        init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
        output = result.get("structured_output")
        called = isinstance(output, dict) and isinstance(output.get("name"), str)
        said = "".join(b.get("text", "") for m in replies for b in m.get("content") or [] if b.get("type") == "text")
        return CliReply(
            name=output["name"] if called else None,
            arguments=str(output.get("arguments", "{}")) if called else "{}",
            text="" if called else said,
            input_tokens=sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
            output_tokens=usage.get("output_tokens") or 0,
            meta={
                "provider": "claude-cli",
                "model": answered_by[0],
                "cli_version": init.get("claude_code_version"),
                "effort": self.effort,
                # The CLI may run a small side call of its own; listed so it stays visible.
                "models_billed": sorted(result.get("modelUsage") or {}),
            },
        )


# Stable Codex feature flags that add tools or context of its own. What cannot be switched off (the
# code-mode `exec` tool, sub-agent tools, a few instruction blocks) is listed in the README.
CODEX_DISABLED_FEATURES = ("shell_tool", "sleep_tool", "memories", "plugins", "apps")
# Codex stream items that are not tool use.
CODEX_PASSIVE_ITEMS = {"agent_message", "reasoning", "error"}


class CodexCli:
    """`codex exec` on the ChatGPT subscription login."""

    def __init__(
        self,
        model: str = "gpt-6.1-terra",
        effort: str = "medium",
        executable: str = "codex",
        timeout: float = 300.0,
        runner: Runner = run_cli,
    ):
        self.model, self.effort, self.executable, self.timeout, self.runner = model, effort, executable, timeout, runner

    def command(self, folder: Path, images: list[str]) -> list[str]:
        # model_instructions_file replaces Codex's own base instructions with the policy's system prompt.
        # Image paths are relative because Codex shows them to the model.
        command = [self.executable, "exec", "-m", self.model]
        for image in images:
            command += ["-i", image]
        command += [
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "-s", "read-only",
            "-C", str(folder),
            "--json",
            "--output-schema", str(folder / "schema.json"),
            "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
            "-c", f"model_instructions_file={json.dumps(str(folder / 'system.md'))}",
        ]  # fmt: skip
        for feature in CODEX_DISABLED_FEATURES:
            command += ["--disable", feature]
        return [*command, "-"]

    def call(self, system: str, parts: list[Part], schema: dict) -> CliReply:
        # A fresh folder holding only what the model is sent anyway; nothing of the repository is in reach
        # by a relative path.
        with tempfile.TemporaryDirectory(prefix="hri-cli-") as tmp:
            folder = Path(tmp).resolve()
            images, text = [], []
            for kind, value in parts:
                if kind == "image":
                    images.append(f"image_{len(images) + 1:02d}.png")
                    (folder / images[-1]).write_bytes(value)
                    text.append(f"[attached image {len(images)}: {images[-1]}]")
                else:
                    text.append(value)
            (folder / "system.md").write_text(system)
            (folder / "schema.json").write_text(json.dumps(schema))
            events = json_lines(self.runner(self.command(folder, images), "\n".join(text), folder, self.timeout))
        items = [e["item"] for e in events if e.get("type") == "item.completed" and isinstance(e.get("item"), dict)]
        # Codex keeps tools that can read files. A reply that used one is not an answer from the
        # prompt alone, so the request is failed and sent again.
        tools = sorted({str(i.get("type")) for i in items} - CODEX_PASSIVE_ITEMS)
        if tools:
            raise CliError(f"codex used harness tools {tools}; the reply is discarded")
        done = next((e for e in reversed(events) if e.get("type") == "turn.completed"), None)
        messages = [str(i.get("text") or "") for i in items if i.get("type") == "agent_message"]
        if done is None or not messages:
            failure = next((e for e in reversed(events) if e.get("type") in ("turn.failed", "error")), None)
            raise CliError(f"codex finished without an answer: {json.dumps(failure)[:400]}")
        usage = done.get("usage") or {}
        try:
            output = json.loads(messages[-1])
        except ValueError:
            output = None
        called = isinstance(output, dict) and isinstance(output.get("name"), str)
        return CliReply(
            name=output["name"] if called else None,
            arguments=str(output.get("arguments", "{}")) if called else "{}",
            text="" if called else messages[-1],
            input_tokens=usage.get("input_tokens") or 0,
            output_tokens=usage.get("output_tokens") or 0,
            # The event stream does not name the answering model; this is the one requested.
            meta={"provider": "codex-cli", "model": self.model, "effort": self.effort},
        )


# -- httpx transport ----------------------------------------------------------------


class CliTransport(httpx.BaseTransport):
    """Answers chat-completions requests with CLI calls.

    After `limit` failed calls in a row (usage limit reached, login expired) it stops calling the
    CLI and fails every further request at once, so a run ends quickly instead of grinding on.
    """

    def __init__(self, cli, limit: int = 3):
        self.cli, self.limit = cli, limit
        self.calls = 0
        self._failures = 0

    @property
    def tripped(self) -> bool:
        return self._failures >= self.limit

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.tripped:
            return self._failed(f"{self.limit} CLI calls in a row failed; not calling again")
        body = json.loads(request.read())
        messages, tools = body["messages"], body.get("tools") or []
        started = time.monotonic()
        self.calls += 1
        try:
            reply = self.cli.call(render_system(messages, tools), render_conversation(messages), reply_schema(tools))
        except CliError as exc:
            self._failures += 1
            return self._failed(str(exc))
        self._failures = 0
        message: dict = {"role": "assistant", "content": reply.text or None}
        if reply.name is not None:
            call = {"name": reply.name, "arguments": reply.arguments}
            message["tool_calls"] = [{"id": f"cli_{self.calls}", "type": "function", "function": call}]
        return httpx.Response(
            200,
            json={
                "model": reply.meta.get("model"),
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if reply.name else "stop"}],
                "usage": {"prompt_tokens": reply.input_tokens, "completion_tokens": reply.output_tokens},
                # Not part of the chat format: kept so the wire capture shows how the answer was obtained.
                "cli": {**reply.meta, "latency_s": round(time.monotonic() - started, 3)},
            },
        )

    @staticmethod
    def _failed(reason: str) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": reason}})
