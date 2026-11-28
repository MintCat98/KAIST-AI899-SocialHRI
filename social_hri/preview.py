"""Render a sample scene to check the avatar, items and cameras.

    uv run python -m social_hri.preview --out outputs/hri/preview.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from .scene import Camera, Item, Person, SceneSpec
from .sim import HriSim

CAMERAS = {
    "robot_side": Camera((0.05, 0.0, 1.95), (0.95, 0.0, 0.95), 62.0),
    "behind_person": Camera((1.75, 0.75, 2.2), (0.55, 0.0, 0.8), 50.0),
}


def sample_spec(camera: Camera) -> SceneSpec:
    return SceneSpec(
        persons=(Person("A", (1.12, 0.0), math.pi, show_label=True),),
        items=(Item("cup_0", "mug", (0.55, 0.18), 0.3, "07"), Item("cup_1", "mug", (0.55, -0.18), 2.0, "42")),
        camera=camera,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs/hri/preview.png"))
    args = parser.parse_args()

    sim = HriSim()
    tiles = []
    for camera in CAMERAS.values():
        sim.load(sample_spec(camera), seed=0)
        tiles.append(sim.render())
    sim.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.out, np.concatenate(tiles, axis=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
