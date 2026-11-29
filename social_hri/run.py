"""Run Social-HRI episodes with one model and store per-episode results.

    uv run python -m social_hri.run --task t1 --model scripted
    uv run python -m social_hri.run --task t1 --model fable --layouts 10
    uv run python -m social_hri.run --task t1 --model astra --layouts 10
    uv run python -m social_hri.run --task t1 --model opus_cli --resume

Output: <out>/<task>/<model>/{episodes/*.json, videos/*.mp4, requests/, logs/}.
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path

from inspect_robots import eval as run_eval

from .embodiment import HriEmbodiment
from .grading import grade
from .models import Guarded
from .policy import CodePolicy, ScriptedPolicy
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

CONNECTION_ERROR = "connection_error"
TASKS = {
    "t1": t1_episodes,
    "t2": partial(t2_episodes, condition="explicit"),
    "t2_spontaneous": partial(t2_episodes, condition="spontaneous"),
    "t3": partial(t3_episodes, condition="implicit"),
    "t3_explicit": partial(t3_episodes, condition="explicit"),
    "t4": partial(t4_episodes, condition="attribute"),
    "t4_preference": partial(t4_episodes, condition="preference"),
}
# Stand-in models that need no API: the answer-aware baseline and an image-frame control (T1 only).
BASELINES = {"scripted": scripted_plan, "camera_frame": camera_frame_plan}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal KEY=VALUE loader so API keys can live in an untracked .env file."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def make_model(name: str, model_id: str | None = None):
    if name in BASELINES:
        return None
    from .providers import make_provider

    return Guarded(make_provider(name, model_id))


def stored_rows(out: Path) -> dict[str, dict]:
    """Episodes already graded in this folder; anything else (errors, missing files) is still to run."""
    rows = {}
    for path in sorted((out / "episodes").glob("*.json")):
        row = json.loads(path.read_text())
        if "outcome" in row:
            rows[row["id"]] = row
    return rows


class EpisodeSink:
    """Grades each finished trial from its record and writes the episode file and video."""

    def __init__(self, out: Path, task, episodes: list[Episode], embodiment: HriEmbodiment, model: str):
        self.out, self.embodiment, self.model = out, embodiment, model
        self.scenes = {scene.id: scene for scene in task.scenes}
        self.episodes = {episode.id: episode for episode in episodes}
        self.rows: dict[str, dict] = {}
        (out / "episodes").mkdir(parents=True, exist_ok=True)
        (out / "videos").mkdir(parents=True, exist_ok=True)

    def on_eval_start(self, spec) -> None: ...

    def on_trial_start(self, scene_id: str, epoch: int) -> None: ...

    def log_step(self, t, observation, action, result) -> None: ...

    def on_eval_end(self, log) -> None: ...

    def on_trial_end(self, record) -> None:
        scene, episode = self.scenes[record.scene_id], self.episodes[record.scene_id]
        transcript = record.policy_transcript if isinstance(record.policy_transcript, dict) else {}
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
            "stop_reason": transcript.get("stop_reason"),
            "steps": len(record.steps),
            "transcript": transcript,
        }
        if record.status == "success":
            row["outcome"] = grade(record, scene.target)
        self.rows[episode.id] = row
        (self.out / "episodes" / f"{episode.id}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
        self.embodiment.save_video(self.out / "videos" / f"{episode.id}.mp4")


def run(
    task_name: str,
    model_name: str,
    out: Path,
    layouts: int,
    seed: int,
    retries: int = 2,
    model_id: str | None = None,
    resume: bool = False,
) -> dict[str, dict]:
    sim = HriSim()
    episodes = TASKS[task_name](sim, layouts, seed)
    out = out / task_name / model_name
    embodiment = HriEmbodiment(episodes, sim=sim)
    model = make_model(model_name, model_id)
    # Layouts depend only on (seed, layout index), so a rerun meets the same scenes.
    done = stored_rows(out) if resume else {}
    rows: dict[str, dict] = {e.id: done[e.id] for e in episodes if e.id in done}
    pending = [e for e in episodes if e.id not in rows]
    # API failures are not model mistakes: those episodes are rerun on the same scene and seed.
    for _ in range(1 + retries):
        if not pending or getattr(model, "tripped", False):
            break
        task = to_task(f"hri-{task_name}", pending)
        sink = EpisodeSink(out, task, pending, embodiment, model_name)
        policy = ScriptedPolicy(BASELINES[model_name], model_name) if model is None else CodePolicy(model, artifact_dir=out / "requests")
        run_eval(task, policy, embodiment, log_dir=str(out / "logs"), sinks=[sink], seed=seed)
        rows.update(sink.rows)
        pending = [e for e in pending if sink.rows.get(e.id, {}).get("stop_reason") == CONNECTION_ERROR]
    embodiment.close()
    if getattr(model, "tripped", False):
        print(f"stopped: {model.limit} model calls in a row failed; {len(pending)} episodes left. "
              "Rerun the same command with --resume once the CLI or API answers again.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="t1")
    parser.add_argument("--model", default="scripted", help="astra, fable (API), opus_cli, terra_cli (subscription CLI), or a baseline: scripted, camera_frame")
    parser.add_argument("--layouts", type=int, help="number of layouts (default: 10 for t1, 4 otherwise)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-id", help="override the provider model ID")
    parser.add_argument("--out", type=Path, default=Path("outputs/hri"))
    parser.add_argument("--resume", action="store_true", help="keep episodes already graded in --out and run the rest")
    args = parser.parse_args()

    load_dotenv()
    layouts = args.layouts or (10 if args.task == "t1" else 4)
    rows = run(args.task, args.model, args.out, layouts, args.seed, model_id=args.model_id, resume=args.resume)
    for row in rows.values():
        outcome = row.get("outcome") or {}
        print(f"{row['id']:<18} {row['status']:<8} {outcome.get('category', row.get('stop_reason') or '-'):<16} "
              f"choice={outcome.get('choice')} achieved={outcome.get('achieved')} steps={row['steps']}")
    done = [r["outcome"] for r in rows.values() if "outcome" in r]
    print(f"choice correct {sum(o['choice_correct'] for o in done)}/{len(rows)}, "
          f"task success {sum(o['success'] for o in done)}/{len(rows)}")


if __name__ == "__main__":
    main()
