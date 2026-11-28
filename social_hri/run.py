"""Run Social-HRI episodes with one model and store per-episode results.

    uv run python -m social_hri.run --task t1 --model scripted
    uv run python -m social_hri.run --task t1 --model fable --layouts 10
    uv run python -m social_hri.run --task t1 --model astra --layouts 10

Output: <out>/<task>/<model>/{episodes/*.json, videos/*.mp4, requests/, logs/}.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from inspect_robots import eval as run_eval

from .embodiment import HriEmbodiment
from .grading import pick_outcome
from .models import ScriptedModel
from .policy import CodePolicy
from .sim import HriSim
from .tasks import Episode, scripted_camera_frame, scripted_pick, t1_episodes, to_task

CONNECTION_ERROR = "connection_error"
TASKS = {"t1": t1_episodes}
# Stand-in models that need no API: the answer-aware baseline and an image-frame control.
BASELINES = {"scripted": scripted_pick, "camera_frame": scripted_camera_frame}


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
        return ScriptedModel(BASELINES[name], name)
    from .providers import make_provider

    return make_provider(name, model_id)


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
            outcome = pick_outcome(record, scene.target)
            row["outcome"] = {
                "category": outcome.category,
                "selected": outcome.selected,
                "held": outcome.held,
                "selection_correct": outcome.selection_correct,
                "success": outcome.success,
                "detail": outcome.detail,
            }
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
) -> dict[str, dict]:
    sim = HriSim()
    episodes = TASKS[task_name](sim, layouts, seed)
    out = out / task_name / model_name
    embodiment = HriEmbodiment(episodes, sim=sim)
    model = make_model(model_name, model_id)
    rows: dict[str, dict] = {}
    pending = episodes
    # API failures are not model mistakes: those episodes are rerun on the same scene and seed.
    for _ in range(1 + retries):
        task = to_task(f"hri-{task_name}", pending)
        sink = EpisodeSink(out, task, pending, embodiment, model_name)
        policy = CodePolicy(model, artifact_dir=out / "requests")
        run_eval(task, policy, embodiment, log_dir=str(out / "logs"), sinks=[sink], seed=seed)
        rows.update(sink.rows)
        pending = [e for e in pending if sink.rows.get(e.id, {}).get("stop_reason") == CONNECTION_ERROR]
        if not pending:
            break
    embodiment.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="t1")
    parser.add_argument("--model", default="scripted", help="astra, fable, or a baseline: scripted, camera_frame")
    parser.add_argument("--layouts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-id", help="override the provider model ID")
    parser.add_argument("--out", type=Path, default=Path("outputs/hri"))
    args = parser.parse_args()

    load_dotenv()
    rows = run(args.task, args.model, args.out, args.layouts, args.seed, model_id=args.model_id)
    for row in rows.values():
        outcome = row.get("outcome") or {}
        print(f"{row['id']:<16} {row['status']:<8} {outcome.get('category', row.get('stop_reason') or '-'):<16} "
              f"selected={outcome.get('selected')} held={outcome.get('held')} steps={row['steps']}")
    done = [r["outcome"] for r in rows.values() if "outcome" in r]
    print(f"selection correct {sum(o['selection_correct'] for o in done)}/{len(rows)}, "
          f"task success {sum(o['success'] for o in done)}/{len(rows)}")


if __name__ == "__main__":
    main()
