"""The subscription-CLI bridge, with the CLI subprocess replaced by scripted output."""

import base64
import json

import httpx
import pytest

from social_hri import cli_bridge
from social_hri.cli_bridge import ClaudeCli, CliError, CliTransport, CodexCli
from social_hri.policy import make_agent_policy
from social_hri.run import API_ERROR, run
from social_hri.scene import MODELS_DIR

needs_sim = pytest.mark.skipif(
    not (MODELS_DIR / "assets" / "mug").exists(), reason="run `uv run prepare.py --sim-task hri_left_right_cup` first"
)
PNG = b"\x89PNG fake image bytes"
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.standard_b64encode(PNG).decode()}}
TOOLS = [
    {"type": "function", "function": {"name": name, "description": f"about {name}", "parameters": {"type": "object"}}}
    for name in ("move_to", "done")
]
MESSAGES = [
    {"role": "system", "content": "You control a robot."},
    {"role": "user", "content": "Goal: pick the cup"},
    {"role": "user", "content": [{"type": "text", "text": "camera 'scene':"}, IMAGE, {"type": "text", "text": "camera 'top':"}, IMAGE]},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "move_to", "arguments": '{"targets": {"right_x": 0.2}}'}}]},
    {"role": "tool", "tool_call_id": "1", "content": "executing move_to over 72 steps"},
]
MOVE = {"name": "move_to", "arguments": json.dumps({"targets": {"right_x": 0.2, "right_z": 0.15}, "note": "Moving over the table."})}
DONE = {"name": "done", "arguments": json.dumps({"summary": "finished", "hindsight": "none"})}


def claude_output(output, model="claude-opus-5-5", error=None):
    events = [
        {"type": "system", "subtype": "init", "claude_code_version": "2.1.332", "tools": ["StructuredOutput"]},
        {"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": "thinking aloud"}]}},
        {"type": "result", "is_error": error is not None, "result": error, "structured_output": output,
         "usage": {"input_tokens": 2, "cache_creation_input_tokens": 100, "output_tokens": 7}, "modelUsage": {model: {}}},
    ]  # fmt: skip
    return "\n".join(json.dumps(event) for event in events)


def codex_output(text, used_tool=False):
    items = [{"type": "command_execution"}] if used_tool else []
    events = [{"type": "item.completed", "item": item} for item in [*items, {"type": "agent_message", "text": text}]]
    events.append({"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 5}})
    return "\n".join(json.dumps(event) for event in events)


class Runner:
    """Stands in for the CLI subprocess: records each call and what the working folder held."""

    def __init__(self, *outputs):
        self.outputs, self.calls = outputs, []

    def __call__(self, argv, stdin, cwd, timeout):
        self.calls.append({"argv": list(argv), "stdin": stdin, "files": {p.name: p.read_bytes() for p in cwd.iterdir()}})
        output = self.outputs[min(len(self.calls), len(self.outputs)) - 1]
        if isinstance(output, Exception):
            raise output
        return output


def test_the_conversation_is_flattened_with_its_images_in_place():
    system = cli_bridge.render_system(MESSAGES, TOOLS)
    assert system.startswith("You control a robot.") and system.endswith(cli_bridge.REPLY_RULE)
    assert "- move_to: about move_to" in system and "- done: about done" in system
    parts = cli_bridge.render_conversation(MESSAGES)
    assert [kind for kind, _ in parts] == ["text", "text", "text", "text", "image", "text", "image", "text", "text", "text"]
    text = [value for kind, value in parts if kind == "text"]
    assert text[1] == "Goal: pick the cup" and text[3:5] == ["camera 'scene':", "camera 'top':"]
    assert text[5] == '[you]\ntool call: move_to {"targets": {"right_x": 0.2}}'
    assert text[6] == "[result of your tool call]\nexecuting move_to over 72 steps"
    assert all(value == PNG for kind, value in parts if kind == "image")
    assert cli_bridge.reply_schema(TOOLS)["properties"]["name"]["enum"] == ["move_to", "done"]


def test_claude_is_called_with_no_tools_and_answers_through_structured_output():
    runner = Runner(claude_output(MOVE))
    reply = ClaudeCli(runner=runner).call("SYSTEM", cli_bridge.render_conversation(MESSAGES), cli_bridge.reply_schema(TOOLS))
    assert (reply.name, json.loads(reply.arguments)["targets"]["right_x"]) == ("move_to", 0.2)
    assert reply.input_tokens == 102 and reply.meta["models_billed"] == ["claude-opus-5-5"]
    call = runner.calls[0]
    argv = call["argv"]
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--system-prompt") + 1] == "SYSTEM"
    assert json.loads(argv[argv.index("--json-schema") + 1])["required"] == ["name", "arguments"]
    assert "--fallback-model" not in argv and call["files"] == {}
    content = json.loads(call["stdin"])["message"]["content"]
    assert [block["type"] for block in content][3:7] == ["text", "image", "text", "image"]
    assert content[4]["source"]["data"] == base64.standard_b64encode(PNG).decode()


def test_claude_replies_that_cannot_be_scored_are_failures():
    schema, parts = cli_bridge.reply_schema(TOOLS), cli_bridge.render_conversation(MESSAGES)
    with pytest.raises(CliError, match="not claude-opus-5-5"):
        ClaudeCli(runner=Runner(claude_output(MOVE, model="claude-haiku-5-5"))).call("S", parts, schema)
    with pytest.raises(CliError, match="usage limit"):
        ClaudeCli(runner=Runner(claude_output(None, error="usage limit reached"))).call("S", parts, schema)
    with pytest.raises(CliError, match="no result event"):
        ClaudeCli(runner=Runner("not json")).call("S", parts, schema)
    # An answer in plain text is the model's own reply: it goes back to the policy without a tool call.
    reply = ClaudeCli(runner=Runner(claude_output(None))).call("S", parts, schema)
    assert reply.name is None and reply.text == "thinking aloud"


def test_codex_gets_the_images_as_files_and_a_reply_that_used_a_tool_is_discarded():
    runner = Runner(codex_output(json.dumps(DONE)), codex_output(json.dumps(DONE), used_tool=True), codex_output("just text"))
    cli = CodexCli(runner=runner)
    schema, parts = cli_bridge.reply_schema(TOOLS), cli_bridge.render_conversation(MESSAGES)
    reply = cli.call("SYSTEM", parts, schema)
    assert reply.name == "done" and reply.input_tokens == 50
    call = runner.calls[0]
    argv = call["argv"]
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "-i"] == ["image_01.png", "image_02.png"] and argv[-1] == "-"
    assert call["files"]["image_01.png"] == PNG and call["files"]["system.md"] == b"SYSTEM"
    assert set(call["files"]) == {"image_01.png", "image_02.png", "system.md", "schema.json"}
    assert "camera 'scene':\n[attached image 1: image_01.png]\ncamera 'top':\n[attached image 2: image_02.png]" in call["stdin"]
    with pytest.raises(CliError, match="harness tools"):
        cli.call("SYSTEM", parts, schema)
    assert cli.call("SYSTEM", parts, schema).name is None


def test_api_keys_are_kept_from_the_cli():
    env = {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "b", "CODEX_API_KEY": "c", "PATH": "/bin", "HOME": "/home/u"}
    assert cli_bridge.subscription_env(env) == {"PATH": "/bin", "HOME": "/home/u"}


def test_the_transport_returns_a_chat_tool_call_and_stops_after_repeated_failures():
    runner = Runner(claude_output(MOVE), CliError("usage limit reached"))
    transport = CliTransport(ClaudeCli(runner=runner))
    client = httpx.Client(transport=transport, base_url=cli_bridge.BASE_URL)
    body = {"model": "claude-opus-5-5", "messages": MESSAGES, "tools": TOOLS}
    first = client.post("/chat/completions", json=body).json()
    call = first["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call == MOVE and first["usage"]["prompt_tokens"] == 102 and first["cli"]["provider"] == "claude-cli"
    failed = [client.post("/chat/completions", json=body) for _ in range(5)]
    assert {response.status_code for response in failed} == {503} and transport.tripped
    assert "usage limit reached" in failed[0].json()["error"]["message"]
    # One answered call and three failed ones reached the CLI; the last two requests did not.
    assert len(runner.calls) == 4


@needs_sim
def test_an_episode_runs_through_the_bridge_and_is_graded(tmp_path):
    runner = Runner(claude_output(MOVE), claude_output(DONE))
    policy = make_agent_policy("opus_cli", cli_runner=runner, backoff_s=0.0)
    assert (policy.config.model, policy.config.wire) == ("claude-opus-5-5", "chat")
    row = run("t1", "opus_cli", tmp_path, layouts=1, seed=0, policy=policy)["t1-L00-left"]
    assert row["stop_reason"] == "done" and row["steps"] > 30 and row["outcome"]["category"] == "no_selection"
    first = json.loads(runner.calls[0]["stdin"])["message"]["content"]
    assert sum(block["type"] == "image" for block in first) == 4
    text = "\n".join(block.get("text", "") for block in first) + runner.calls[0]["argv"][runner.calls[0]["argv"].index("--system-prompt") + 1]
    assert row["instruction"] in text and "Embodiment bounds" in text and "- move_to:" in text
    for hidden in ("cup_", "target_item", "camera_relation", row["answer"]["target_item"]):
        assert hidden not in text
    # The second call carries the first tool call and its result back to the model.
    second = "\n".join(block.get("text", "") for block in json.loads(runner.calls[1]["stdin"])["message"]["content"])
    assert "[you]\ntool call: move_to" in second and "executing move_to over" in second


@needs_sim
def test_a_cli_that_stops_answering_leaves_the_episodes_unscored(tmp_path, capsys):
    runner = Runner(CliError("usage limit reached"))
    policy = make_agent_policy("terra_cli", cli_runner=runner, backoff_s=0.0)
    rows = run("t1", "terra_cli", tmp_path, layouts=1, seed=0, policy=policy)
    assert all(row["stop_reason"] == API_ERROR and "outcome" not in row for row in rows.values())
    # Three failures trip the bridge; the second episode fails without another CLI call.
    assert len(runner.calls) == 3 and "every request failed" in capsys.readouterr().out
