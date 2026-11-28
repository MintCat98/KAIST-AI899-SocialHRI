"""Subprocess plumbing for providers that call a logged-in subscription CLI instead of an API."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from ..models import ModelConnectionError

# With one of these set, a CLI bills the metered API key instead of the subscription login.
BILLING_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_", "CODEX_API_KEY")

Runner = Callable[[Sequence[str], str, Path, float], str]


def subscription_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    return {key: value for key, value in source.items() if not key.startswith(BILLING_ENV_PREFIXES)}


def run_cli(argv: Sequence[str], stdin: str, cwd: Path, timeout: float) -> str:
    """Run one CLI call and return its stdout; every failure to get an answer is a connection error."""
    try:
        done = subprocess.run(
            list(argv), input=stdin, cwd=cwd, env=subscription_env(), capture_output=True, text=True, timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ModelConnectionError(f"{argv[0]} is not installed or not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise ModelConnectionError(f"{argv[0]} gave no answer within {timeout:.0f}s") from exc
    if done.returncode != 0:
        raise ModelConnectionError(f"{argv[0]} exited with {done.returncode}: {_failure(done.stdout, done.stderr)}")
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
