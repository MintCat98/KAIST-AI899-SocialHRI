"""Run Social-HRI episodes with one model and store per-episode results.

    uv run python -m social_hri.run --task t1 --model scripted
    uv run python -m social_hri.run --task t1 --model fable --layouts 10
    uv run python -m social_hri.run --task t1 --model opus_cli --resume

A model moves the arms through end-effector targets (inspect-robots-agent), reached by API
(fable, astra) or by a subscription CLI (opus_cli, terra_cli); the baselines run the skills on
the joint interface.
Output: <out>/<task>/<model>/{episodes/*.json, videos/*.mp4, logs/}. The requests sent to a model
are in logs/wire/, its conversation in logs/transcripts/.
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path

from inspect_robots import eval as run_eval

from .embodiment import HriEmbodiment
from .grading import evidence, grade
from .policy import MAX_LLM_CALLS, MODELS, ScriptedPolicy, make_agent_policy
from .sim import HriSim
from .tasks import (
    Episode,
    camera_frame_plan,
    scripted_plan,
    t1_episodes,
    t2_episodes,
    t3_episodes,
    t4_episodes,
    to_task,
)

API_ERROR = "api_error"
POLICY_ERROR = "policy_error"
# How inspect-robots-agent words a request that never got an answer (API or CLI); not the model's doing.
_API_FAILURES = ("LLM request failed", "LLM request rejected", "LLM response failed")
# Control steps per episode (about 30 per second of robot time).
SCRIPTED_STEPS = 1500
AGENT_STEPS = 6000
# Bounds clamp and per-step limit from the declared action box, as the inspect-robots CLI applies.
GUARDS = ["clamp", "delta-limit"]
TASKS = {
    "t1": t1_episodes,
    "t2": partial(t2_episodes, condition="explicit"),
    "t2_spontaneous": partial(t2_episodes, condition="spontaneous"),
    "t3": partial(t3_episodes, condition="implicit"),
    "t3_explicit": partial(t3_episodes, condition="explicit"),
    "t4": partial(t4_episodes, condition="attribute"),
    "t4_preference": partial(t4_episodes, condition="preference"),
}
# Stand-in policies that need no API: the answer-aware baseline and an image-frame control (T1 only).
BASELINES = {"scripted": scripted_plan, "camera_frame": camera_frame_plan}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal KEY=VALUE loader so API keys can live in an untracked .env file."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def stored_rows(out: Path) -> dict[str, dict]:
    """Episodes already graded in this folder; anything else (errors, missing files) is still to run."""
    rows = {}
    for path in sorted((out / "episodes").glob("*.json")):
        row = json.loads(path.read_text())
        if "outcome" in row:
            rows[row["id"]] = row
    return rows


def stop_reason(record) -> str:
    """How the trial ended. A model that stops answering with tool calls is scored; a failed request is not."""
    if record.status == "success":
        return str(record.termination_reason)
    error = record.error or ""
    if any(marker in error for marker in _API_FAILURES):
        return API_ERROR
    return POLICY_ERROR if error.startswith("PolicyError") else "run_error"


class EpisodeSink:
    """Grades each finished trial from its record and writes the episode file and video."""

    def __init__(self, out: Path, task, episodes: list[Episode], embodiment: HriEmbodiment, model: str):
        self.out, self.embodiment, self.model = out, embodiment, model
        self.scenes = {scene.id: scene for scene in task.scenes}
        self.episodes = {episode.id: episode for episode in episodes}
        self.rows: dict[str, dict] = {}
        self.records: dict[str, object] = {}
        (out / "episodes").mkdir(parents=True, exist_ok=True)
        (out / "videos").mkdir(parents=True, exist_ok=True)

    def on_eval_start(self, spec) -> None: ...

    def on_trial_start(self, scene_id: str, epoch: int) -> None: ...

    def log_step(self, t, observation, action, result) -> None: ...

    def on_eval_end(self, log) -> None: ...

    def on_trial_end(self, record) -> None:
        scene, episode = self.scenes[record.scene_id], self.episodes[record.scene_id]
        reason = stop_reason(record)
        row = {
            "id": episode.id,
            "task": episode.task,
            "model": self.model,
            "meta": episode.meta,
            "instruction": episode.instruction,
            "answer": episode.answer,
            "status": record.status,
            "error": record.error,
            "termination": record.termination_reason,
            "termination_detail": record.termination_detail,
            "stop_reason": reason,
            "steps": len(record.steps),
            "transcript": record.policy_transcript,
        }
        if reason in (API_ERROR, "run_error"):
            row["status"] = "error"
        else:
            row["outcome"] = grade(record, scene.target)
            row["evidence"] = evidence(record)
        self.rows[episode.id], self.records[episode.id] = row, record
        self._write(row)
        self.embodiment.save_video(self.out / "videos" / f"{episode.id}.mp4")

    def _write(self, row: dict) -> None:
        (self.out / "episodes" / f"{row['id']}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))

    def add_usage(self) -> None:
        """Token counts and the model's closing note; the policy adds them once the trial has been reported."""
        for episode_id, record in self.records.items():
            extra = {key: record.metadata[key] for key in ("llm_usage", "hindsight") if key in record.metadata}
            if extra:
                self.rows[episode_id].update(extra)
                self._write(self.rows[episode_id])


def run(
    task_name: str,
    model_name: str,
    out: Path,
    layouts: int,
    seed: int,
    retries: int = 2,
    model_id: str | None = None,
    resume: bool = False,
    max_llm_calls: int = MAX_LLM_CALLS,
    max_steps: int | None = None,
    effort: str | None = None,
    depth: bool = False,
    policy=None,
) -> dict[str, dict]:
    """`policy` replaces the one built from `model_name` (tests pass an agent on a scripted transport)."""
    baseline = model_name in BASELINES and policy is None
    sim = HriSim()
    episodes = TASKS[task_name](sim, layouts, seed)
    out = out / task_name / model_name
    embodiment = HriEmbodiment(episodes, sim=sim, control="joints" if baseline else "eef", depth=depth)
    if policy is None:
        policy = (
            ScriptedPolicy(BASELINES[model_name], model_name)
            if baseline
            else make_agent_policy(model_name, model_id, max_llm_calls=max_llm_calls, effort=effort, depth=depth)
        )
    max_steps = max_steps or (SCRIPTED_STEPS if baseline else AGENT_STEPS)
    # Layouts depend only on (seed, layout index), so a rerun meets the same scenes.
    done = stored_rows(out) if resume else {}
    rows: dict[str, dict] = {e.id: done[e.id] for e in episodes if e.id in done}
    pending = [e for e in episodes if e.id not in rows]
    # API failures are not model mistakes: those episodes are rerun on the same scene and seed.
    for _ in range(1 + retries):
        if not pending:
            break
        task = to_task(f"hri-{task_name}", pending, max_steps=max_steps)
        sink = EpisodeSink(out, task, pending, embodiment, model_name)
        run_eval(
            task,
            policy,
            embodiment,
            log_dir=str(out / "logs"),
            sinks=[sink],
            seed=seed,
            guard=None if baseline else GUARDS,
        )
        sink.add_usage()
        rows.update(sink.rows)
        failed = [e for e in pending if sink.rows.get(e.id, {}).get("stop_reason") == API_ERROR]
        if failed and len(failed) == len(pending):
            print(f"stopped: every request failed; {len(failed)} episodes left. "
                  "Rerun the same command with --resume once the API or CLI answers again.")
            break
        pending = failed
    embodiment.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="t1")
    parser.add_argument("--model", default="scripted", choices=[*MODELS, *BASELINES], help="fable, astra (API), opus_cli, terra_cli (subscription CLI), or a baseline")
    parser.add_argument("--layouts", type=int, help="number of layouts (default: 10 for t1, 4 otherwise)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-id", help="override the provider model ID")
    parser.add_argument("--out", type=Path, default=Path("outputs/hri"))
    parser.add_argument("--resume", action="store_true", help="keep episodes already graded in --out and run the rest")
    parser.add_argument("--max-llm-calls", type=int, default=MAX_LLM_CALLS, help="model turns per episode")
    parser.add_argument("--max-steps", type=int, help=f"control steps per episode (default: {AGENT_STEPS} for a model)")
    parser.add_argument("--effort", help="reasoning effort (default: the provider's own for an API, medium for a CLI)")
    parser.add_argument("--depth", action="store_true", help="also send a depth render of every camera")
    args = parser.parse_args()

    load_dotenv()
    layouts = args.layouts or (10 if args.task == "t1" else 4)
    rows = run(
        args.task, args.model, args.out, layouts, args.seed, model_id=args.model_id, resume=args.resume,
        max_llm_calls=args.max_llm_calls, max_steps=args.max_steps, effort=args.effort, depth=args.depth,
    )  # fmt: skip
    for row in rows.values():
        outcome = row.get("outcome") or {}
        print(f"{row['id']:<18} {row['status']:<8} {outcome.get('category', row.get('stop_reason') or '-'):<16} "
              f"choice={outcome.get('choice')} achieved={outcome.get('achieved')} steps={row['steps']}")
    done = [r["outcome"] for r in rows.values() if "outcome" in r]
    print(f"choice correct {sum(o['choice_correct'] for o in done)}/{len(rows)}, "
          f"task success {sum(o['success'] for o in done)}/{len(rows)}")


if __name__ == "__main__":
    main()
