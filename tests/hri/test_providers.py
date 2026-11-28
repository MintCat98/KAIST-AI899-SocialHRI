import base64
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import anthropic
import openai
import pytest

from social_hri.models import Guarded, ModelConnectionError, ModelReply, ModelRequest
from social_hri.providers._cli import run_cli
from social_hri.providers.astra import AstraModel
from social_hri.providers.fable import FableModel
from social_hri.providers.opus_cli import OpusCliModel
from social_hri.providers.terra_cli import TerraCliModel
from social_hri.run import stored_rows

REQUEST = ModelRequest(system="SYSTEM", text="Instruction: test", image_png=b"\x89PNG-bytes", camera="scene")
CODE = "def policy(robot):\n    return robot.finish()\n"
# Stand-in for the HTTP request the SDK errors carry.
HTTP_REQUEST = SimpleNamespace(headers={}, url="https://example.invalid", method="POST")


class FakeAnthropic:
    def __init__(self, error=None):
        self.calls, self.error = [], error
        self.messages = SimpleNamespace(stream=self._stream)

    @contextmanager
    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=CODE)],
            model="claude-fable-5-2",
            usage=SimpleNamespace(input_tokens=1200, output_tokens=40),
            stop_reason="end_turn",
            stop_details=None,
        )
        yield SimpleNamespace(get_final_message=lambda: message)


class FakeOpenAI:
    def __init__(self, error=None):
        self.calls, self.error = [], error
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            output_text=CODE,
            model="gpt-6-astra",
            usage=SimpleNamespace(input_tokens=1100, output_tokens=35),
            status="completed",
            incomplete_details=None,
        )


def test_fable_request_shape_and_reply():
    client = FakeAnthropic()
    reply = FableModel(client=client).generate(REQUEST)
    (call,) = client.calls
    assert call["model"] == "claude-fable-5-2" and call["system"] == "SYSTEM"
    assert "temperature" not in call and "thinking" not in call and "fallbacks" not in call
    image, text = call["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/png" and text == {"type": "text", "text": REQUEST.text}
    assert reply.text == CODE and reply.model == "claude-fable-5-2"
    assert (reply.input_tokens, reply.output_tokens) == (1200, 40)


def test_astra_request_shape_and_reply():
    client = FakeOpenAI()
    reply = AstraModel(client=client).generate(REQUEST)
    (call,) = client.calls
    assert call["model"] == "gpt-6-astra" and call["instructions"] == "SYSTEM"
    image, text = call["input"][0]["content"]
    assert image["image_url"].startswith("data:image/png;base64,") and text["text"] == REQUEST.text
    assert reply.text == CODE and (reply.input_tokens, reply.output_tokens) == (1100, 35)


def test_both_providers_receive_the_same_image_bytes():
    a, o = FakeAnthropic(), FakeOpenAI()
    FableModel(client=a).generate(REQUEST)
    AstraModel(client=o).generate(REQUEST)
    sent_to_claude = a.calls[0]["messages"][0]["content"][0]["source"]["data"]
    sent_to_openai = o.calls[0]["input"][0]["content"][0]["image_url"].split(",", 1)[1]
    assert sent_to_claude == sent_to_openai


@pytest.mark.parametrize(
    ("model", "error"),
    [
        (FableModel, anthropic.APIConnectionError(request=HTTP_REQUEST)),
        (AstraModel, openai.APIConnectionError(request=HTTP_REQUEST)),
    ],
)
def test_transport_failures_are_not_model_mistakes(model, error):
    client = FakeAnthropic(error) if model is FableModel else FakeOpenAI(error)
    with pytest.raises(ModelConnectionError):
        model(client=client).generate(REQUEST)


# -- subscription CLI providers ---------------------------------------------------------------


class FakeRunner:
    """Stands in for the subprocess call and keeps what the CLI would have been given."""

    def __init__(self, *events):
        self.stdout = "\n".join(json.dumps(event) for event in events)

    def __call__(self, argv, stdin, cwd, timeout):
        self.argv, self.stdin = list(argv), stdin
        self.files = {path.name: path.read_bytes() for path in Path(cwd).iterdir()}
        return self.stdout


def claude_events(model="claude-opus-5-5", is_error=False):
    return (
        {"type": "system", "subtype": "init", "tools": [], "model": model, "claude_code_version": "2.1.280"},
        {"type": "assistant", "message": {"model": model, "content": [{"type": "thinking", "thinking": ""}]}},
        {"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": CODE}]}},
        {
            "type": "result",
            "is_error": is_error,
            "result": "API Error: 429" if is_error else CODE,
            "stop_reason": "end_turn",
            "num_turns": 1,
            "usage": {"input_tokens": 2, "cache_creation_input_tokens": 1198, "output_tokens": 40},
            "modelUsage": {model: {}},
        },
    )


def codex_events(*extra_items, completed=True):
    items = (*extra_items, {"type": "agent_message", "text": CODE})
    usage = {"input_tokens": 9100, "output_tokens": 35, "reasoning_output_tokens": 12}
    return (
        {"type": "thread.started", "thread_id": "t"},
        {"type": "turn.started"},
        *({"type": "item.completed", "item": item} for item in items),
        *([{"type": "turn.completed", "usage": usage}] if completed else [{"type": "turn.failed", "error": {}}]),
    )


def test_opus_cli_request_shape_and_reply():
    runner = FakeRunner(*claude_events())
    reply = OpusCliModel(runner=runner).generate(REQUEST)
    argv = runner.argv
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5" and argv[argv.index("--effort") + 1] == "medium"
    assert argv[argv.index("--system-prompt") + 1] == "SYSTEM"
    # No tools, no settings files, and nothing that lets another model or an API key answer.
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == ""
    assert "--fallback-model" not in argv and "--bare" not in argv
    assert runner.files == {}
    image, text = json.loads(runner.stdin)["message"]["content"]
    assert base64.standard_b64decode(image["source"]["data"]) == REQUEST.image_png
    assert text == {"type": "text", "text": REQUEST.text}
    assert reply.text == CODE and reply.model == "claude-opus-5-5"
    assert (reply.input_tokens, reply.output_tokens) == (1200, 40)


def test_terra_cli_request_shape_and_reply():
    runner = FakeRunner(*codex_events({"type": "reasoning", "text": ""}))
    reply = TerraCliModel(runner=runner).generate(REQUEST)
    argv = runner.argv
    assert argv[:2] == ["codex", "exec"] and argv[-1] == "-"
    assert argv[argv.index("-m") + 1] == "gpt-6.1-terra" and 'model_reasoning_effort="medium"' in argv
    assert argv[argv.index("-i") + 1] == "image.png" and argv[argv.index("-s") + 1] == "read-only"
    assert "--ignore-user-config" in argv and argv[argv.index("shell_tool") - 1] == "--disable"
    assert runner.files == {"image.png": REQUEST.image_png, "system.md": b"SYSTEM"}
    assert runner.stdin == REQUEST.text
    assert reply.text == CODE and reply.model == "gpt-6.1-terra"
    assert (reply.input_tokens, reply.output_tokens) == (9100, 35)


def test_cli_providers_receive_the_same_image_bytes_and_text():
    claude, codex = FakeRunner(*claude_events()), FakeRunner(*codex_events())
    OpusCliModel(runner=claude).generate(REQUEST)
    TerraCliModel(runner=codex).generate(REQUEST)
    image, text = json.loads(claude.stdin)["message"]["content"]
    assert base64.standard_b64decode(image["source"]["data"]) == codex.files["image.png"] == REQUEST.image_png
    assert text["text"] == codex.stdin == REQUEST.text


@pytest.mark.parametrize(
    ("model", "events"),
    [
        (OpusCliModel, claude_events(is_error=True)),
        # A different model answering is not a result for the model under test.
        (OpusCliModel, claude_events(model="claude-opus-5")),
        (OpusCliModel, claude_events()[:3]),
        # Codex keeps file-reading tools; a reply that used one is rerun, not scored.
        (TerraCliModel, codex_events({"type": "command_execution", "command": "ls"})),
        (TerraCliModel, codex_events(completed=False)),
    ],
)
def test_cli_replies_that_cannot_be_scored_are_not_model_mistakes(model, events):
    with pytest.raises(ModelConnectionError):
        model(runner=FakeRunner(*events)).generate(REQUEST)


def test_cli_calls_run_without_api_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "metered")
    monkeypatch.setenv("OPENAI_API_KEY", "metered")
    monkeypatch.setenv("HRI_TEST_KEPT", "kept")
    names = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HRI_TEST_KEPT")
    script = f"import os, sys; print([k for k in {names} if k in os.environ], sys.stdin.read())"
    assert run_cli([sys.executable, "-c", script], "text", tmp_path, 30).strip() == "['HRI_TEST_KEPT'] text"


def test_cli_process_failures_are_connection_errors(tmp_path):
    failing = 'import sys; print(\'{"type": "result", "result": "usage limit reached"}\'); sys.exit(1)'
    with pytest.raises(ModelConnectionError, match="usage limit reached"):
        run_cli([sys.executable, "-c", failing], "", tmp_path, 30)
    with pytest.raises(ModelConnectionError, match="no answer within"):
        run_cli([sys.executable, "-c", "import time; time.sleep(5)"], "", tmp_path, 0.2)
    with pytest.raises(ModelConnectionError, match="not installed"):
        run_cli(["hri-no-such-cli"], "", tmp_path, 30)


def test_guard_stops_calling_after_repeated_failures():
    class Flaky:
        name, calls, fail = "flaky", 0, True

        def generate(self, request):
            self.calls += 1
            if self.fail:
                raise ModelConnectionError("limit")
            return ModelReply(text=CODE)

    model = Flaky()
    guarded = Guarded(model, limit=3)
    for _ in range(2):
        with pytest.raises(ModelConnectionError):
            guarded.generate(REQUEST)
    model.fail = False
    assert guarded.generate(REQUEST).text == CODE and not guarded.tripped
    model.fail = True
    for _ in range(5):
        with pytest.raises(ModelConnectionError):
            guarded.generate(REQUEST)
    # Two failures before the success, then three more: the last two attempts never reached the model.
    assert guarded.tripped and model.calls == 6


def test_resume_keeps_only_graded_episodes(tmp_path):
    (tmp_path / "episodes").mkdir()
    graded = {"id": "t1-000-left", "outcome": {"success": True}}
    failed = {"id": "t1-000-right", "status": "error", "stop_reason": "connection_error"}
    for row in (graded, failed):
        (tmp_path / "episodes" / f"{row['id']}.json").write_text(json.dumps(row))
    assert stored_rows(tmp_path) == {"t1-000-left": graded}
    assert stored_rows(tmp_path / "missing") == {}
