import pytest

from social_hri.scene import MODELS_DIR


@pytest.fixture(scope="session")
def sim():
    if not (MODELS_DIR / "assets" / "mug").exists():
        pytest.skip("sim assets missing: run `uv run prepare.py --sim-task hri_left_right_cup`")
    from social_hri.sim import HriSim

    sim = HriSim()
    yield sim
    sim.close()


class Capture:
    """Minimal log sink keeping each trial's record."""

    def __init__(self):
        self.records = {}

    def on_eval_start(self, spec): ...

    def on_trial_start(self, scene_id, epoch): ...

    def log_step(self, t, observation, action, result): ...

    def on_eval_end(self, log): ...

    def on_trial_end(self, record):
        self.records[record.scene_id] = record


@pytest.fixture
def play(sim, tmp_path):
    """Run one episode with skill calls (the scripted solution by default); returns (grade, record)."""
    from inspect_robots import eval as run_eval

    from social_hri import grading
    from social_hri.embodiment import HriEmbodiment
    from social_hri.policy import ScriptedPolicy
    from social_hri.tasks import scripted_plan, to_task

    def run(episode, calls=None):
        task = to_task("test", [episode])
        capture = Capture()
        policy = ScriptedPolicy(scripted_plan if calls is None else (lambda scene: calls))
        embodiment = HriEmbodiment([episode], sim=sim, control="joints")
        run_eval(task, policy, embodiment, log_dir=str(tmp_path), sinks=[capture])
        record = capture.records[episode.id]
        return grading.grade(record, task.scenes[0].target), record

    return run
