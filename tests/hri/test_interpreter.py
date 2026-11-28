import pytest

from social_hri.interpreter import (
    Finish,
    PolicyCodeError,
    PolicyRuntimeError,
    Program,
    SkillCall,
    SkillResult,
    ViewRequest,
    extract_code,
)

CAMERAS = ("scene", "wrist", "top")


def run(source: str, results=()):
    """Drive a program with canned skill results; return (calls, outcome)."""
    generator = Program(source, CAMERAS).run()
    calls, pending, queue = [], None, list(results)
    while True:
        try:
            call = generator.send(pending)
        except StopIteration as stop:
            return calls, stop.value
        calls.append(call)
        pending = queue.pop(0) if queue else SkillResult(ok=True, held=True)


def test_example_from_the_plan_finishes_when_held():
    source = """
def policy(robot):
    result = robot.pick("07")
    if result.held:
        return robot.finish()
    return robot.request_view("wrist")
"""
    calls, outcome = run(source)
    assert calls == [SkillCall("pick", {"object_id": "07", "grasp_variant": 0})]
    assert outcome == Finish()


def test_example_requests_a_view_when_not_held():
    source = 'def policy(robot):\n    r = robot.pick("07")\n    if r.held:\n        return robot.finish()\n    return robot.request_view("wrist")\n'
    _, outcome = run(source, [SkillResult(ok=True, held=False)])
    assert outcome == ViewRequest("wrist")


def test_arguments_may_be_computed():
    source = "def policy(robot):\n    angle = 30 * 3\n    robot.rotate_held(-angle)\n    robot.present(person_id='A')\n"
    calls, outcome = run(source)
    assert calls == [SkillCall("rotate_held", {"delta_yaw_deg": -90}), SkillCall("present", {"person_id": "A"})]
    assert outcome is None


def test_markdown_fence_is_stripped():
    assert extract_code("Here you go:\n```python\ndef policy(robot):\n    return robot.finish()\n```\n") == (
        "def policy(robot):\n    return robot.finish()"
    )


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef policy(robot):\n    return robot.finish()\n",
        "def policy(robot):\n    for i in range(3):\n        robot.pick('07')\n",
        "def policy(robot):\n    while True:\n        robot.pick('07')\n",
        "def policy(robot):\n    return open('x')\n",
        "def policy(robot):\n    return robot.__class__\n",
        "def policy(robot):\n    return robot.fly('07')\n",
        "def policy(robot):\n    x = [robot.pick('07')]\n",
        "def policy(robot):\n    f = lambda: 1\n",
        "def policy(robot, extra):\n    return robot.finish()\n",
        "def other(robot):\n    return robot.finish()\n",
        "def policy(robot):\n    return robot.finish(\n",
    ],
)
def test_unsupported_code_is_rejected_before_execution(source):
    with pytest.raises(PolicyCodeError):
        Program(source, CAMERAS)


@pytest.mark.parametrize(
    "call",
    ["robot.rotate_held(270)", "robot.pick(7)", "robot.request_view('door')", "robot.pick()", "robot.present('A', 'B')"],
)
def test_out_of_range_literal_arguments_are_rejected_before_execution(call):
    with pytest.raises(PolicyCodeError):
        Program(f"def policy(robot):\n    {call}\n", CAMERAS)


def test_computed_bad_argument_fails_at_run_time():
    with pytest.raises(PolicyRuntimeError):
        run("def policy(robot):\n    a = 100 * 3\n    robot.rotate_held(a)\n")


def test_undefined_name_fails_at_run_time():
    with pytest.raises(PolicyRuntimeError):
        run("def policy(robot):\n    return robot.pick(target)\n")
