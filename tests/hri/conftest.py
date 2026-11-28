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
