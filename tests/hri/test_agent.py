"""The LLM agent on the eef interface, driven end to end on a scripted HTTP transport."""

import json

import httpx
import pytest

from social_hri import report
from social_hri.policy import AGENT_MODELS, make_agent_policy
from social_hri.run import API_ERROR, POLICY_ERROR, run, stored_rows
from social_hri.scene import MODELS_DIR

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "assets" / "mug").exists(), reason="run `uv run prepare.py --sim-task hri_left_right_cup` first"
)
KEYS = {"ANTHROPIC_API_KEY": "test", "OPENAI_API_KEY": "test"}


def tool_call(name, **arguments):
    call = {"id": "call", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}


NUDGE = tool_call("move_to", targets={"right_x": 0.2, "right_z": 0.15}, note="The right arm is at rest; moving it over the table.")
DONE = tool_call("done", summary="finished", hindsight="none")


class Transport:
    """Answers each request with the next scripted reply (the last one repeats) and keeps the requests."""

    def __init__(self, *replies):
        self.replies, self.requests = replies, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)


def run_agent(tmp_path, *replies, **knobs):
    transport = Transport(*replies)
    policy = make_agent_policy(
        "fable", wire="chat", base_url="http://agent.test/v1", transport=httpx.MockTransport(transport), env={},
        backoff_s=0.0, **knobs,
    )  # fmt: skip
    rows = run("t1", "agent", tmp_path, layouts=1, seed=0, policy=policy)
    return rows["t1-L00-left"], transport, tmp_path / "t1" / "agent"


def text_of(request) -> str:
    """Everything in a request except image bytes."""
    parts = [json.dumps(request["tools"], ensure_ascii=False)]
    for message in request["messages"]:
        content = message.get("content")
        parts += [content] if isinstance(content, str) else [p.get("text", "") for p in content or []]
    return "\n".join(parts)


def test_an_agent_episode_moves_the_arm_and_is_graded_from_the_scene(tmp_path):
    row, transport, out = run_agent(tmp_path, NUDGE, DONE)
    assert row["stop_reason"] == "done" and row["steps"] > 30
    assert row["outcome"]["category"] == "no_selection" and report.cause(row) == "no_selection"
    assert row["llm_usage"]["llm_calls"] == 2
    assert [m["role"] for m in row["transcript"]][:4] == ["system", "user", "user", "assistant"]
    assert (out / "videos" / "t1-L00-left.mp4").exists() and list((out / "logs" / "wire").rglob("calls.jsonl"))
    follow_up = text_of(transport.requests[1])
    assert "executing move_to over" in follow_up and "motion report (right arm): on target." in follow_up


def test_the_first_request_shows_four_cameras_and_no_answer(tmp_path):
    row, transport, _ = run_agent(tmp_path, DONE)
    request = transport.requests[0]
    assert {tool["function"]["name"] for tool in request["tools"]} == {"move_to", "sleep", "done", "give_up"}
    observation = request["messages"][-1]["content"]
    assert sum(part["type"] == "image_url" for part in observation) == 4
    text = text_of(request)
    assert row["instruction"] in text and "left_wrist" in text and "Per-dimension bounds" in text
    for hidden in ("cup_", "target_item", "camera_relation", "image_left", "hands_up", row["answer"]["target_item"]):
        assert hidden not in text


def test_running_out_of_model_turns_is_scored_as_a_budget_failure(tmp_path):
    row, _, _ = run_agent(tmp_path, NUDGE, max_llm_calls=2)
    assert row["llm_usage"]["llm_calls"] == 2 and row["termination"] == "give_up"
    assert "budget exhausted" in row["termination_detail"] and report.cause(row) == "budget_exceeded"


def test_a_model_that_stops_calling_tools_is_scored_not_retried(tmp_path):
    silent = {"choices": [{"message": {"role": "assistant", "content": "I would rather not."}}]}
    row, transport, _ = run_agent(tmp_path, silent)
    assert row["stop_reason"] == POLICY_ERROR and row["outcome"]["category"] == "no_selection"
    # Three turns without a tool call end the trial; the layout has two episodes.
    assert report.cause(row) == "policy_error" and len(transport.requests) == 2 * 3


def test_a_failed_request_is_not_scored(tmp_path, capsys):
    row, transport, out = run_agent(tmp_path, httpx.Response(500, json={"error": "down"}), max_retries=1)
    assert row["stop_reason"] == API_ERROR and row["status"] == "error" and "outcome" not in row
    assert report.cause(row) == "api_error" and stored_rows(out) == {}
    # Both episodes of the layout failed at their first request, so the run stops instead of retrying.
    assert len(transport.requests) == 2 and "every request failed" in capsys.readouterr().out


def test_models_use_their_provider_wire_and_defaults():
    fable = make_agent_policy("fable", env=KEYS).config
    astra = make_agent_policy("astra", "gpt-test", env=KEYS, effort="low").config
    # The provider's own endpoint takes the bare model ID.
    assert (fable.model, fable.wire, fable.depth, fable.images) == (AGENT_MODELS["fable"]["model"].split("/")[1], "messages", "off", "always")
    assert (astra.model, astra.wire, astra.effort) == ("gpt-test", "responses", "low")
    assert fable.effort is None and fable.max_llm_calls == 60
    with pytest.raises(ValueError):
        make_agent_policy("no_such_model", env=KEYS)


def test_resume_keeps_only_graded_episodes(tmp_path):
    (tmp_path / "episodes").mkdir()
    graded = {"id": "t1-000-left", "outcome": {"success": True}}
    failed = {"id": "t1-000-right", "status": "error", "stop_reason": API_ERROR}
    for row in (graded, failed):
        (tmp_path / "episodes" / f"{row['id']}.json").write_text(json.dumps(row))
    assert stored_rows(tmp_path) == {"t1-000-left": graded}
    assert stored_rows(tmp_path / "missing") == {}


def test_the_summary_lists_rates_per_task_and_model_and_one_instruction_per_task(tmp_path):
    def row(task, index, category, correct):
        outcome = {"category": category, "choice": "x", "choice_correct": correct, "achieved": None, "success": category == "success", "detail": ""}
        return {"id": f"{task}-{index}", "instruction": f"instruction of {task}-{index}", "meta": {}, "status": "success", "outcome": outcome}

    for task, model, rows in (
        ("t1", "opus_cli", [row("t1", 0, "success", True), row("t1", 1, "dropped", True), row("t1", 2, "wrong_selection", False)]),
        ("t1", "terra_cli", [row("t1", 0, "success", True), {"id": "t1-1", "instruction": "x", "meta": {}, "status": "error", "stop_reason": API_ERROR}]),
        ("t3", "opus_cli", [row("t3", 5, "success", True)]),
    ):
        folder = tmp_path / task / model / "episodes"
        folder.mkdir(parents=True)
        for item in rows:
            (folder / f"{item['id']}.json").write_text(json.dumps(item))
    text = report.render_summary(report.stored(tmp_path))
    assert "| t1 | opus_cli | 3 | 2/3 (67%) | 1/3 (33%) | 1/2 (50%) | 0 |" in text
    assert "| t1 | terra_cli | 2 | 1/2 (50%) | 1/2 (50%) | 1/1 (100%) | 1 |" in text
    assert "t1 (`t1-0`)\n\n```\ninstruction of t1-0\n```" in text and "instruction of t3-5" in text


def test_summary_translations_match_the_instructions_the_tasks_write(sim):
    from social_hri.tasks import t1_episodes, t2_episodes

    # The first episode of a task is the one the summary shows.
    episodes = [*t1_episodes(sim, 1), t2_episodes(sim, 1, condition="spontaneous")[0], t2_episodes(sim, 1)[0]]
    assert all(episode.instruction in report.INSTRUCTIONS_EN for episode in episodes)
    text = report.render_summary({"t1": {"m": [{"id": "t1-0", "instruction": episodes[0].instruction, "meta": {}, "status": "error"}]}})
    assert '```\nThe person says: "Please pick up the cup on my left."\n```\n\n```\n사람이 말합니다' in text
