"""Render the policy image of every layout to check avatar, items, IDs and cameras.

    uv run python -m social_hri.preview --out outputs/hri/preview.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from .observe import policy_image
from .sim import HriSim
from .tasks import t1_episodes


def contact_sheet(images: list[np.ndarray], columns: int) -> np.ndarray:
    blank = np.full_like(images[0], 255)
    images = images + [blank] * (-len(images) % columns)
    rows = [np.concatenate(images[i : i + columns], axis=1) for i in range(0, len(images), columns)]
    return np.concatenate(rows, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs/hri/preview.png"))
    parser.add_argument("--layouts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--columns", type=int, default=5)
    args = parser.parse_args()

    sim = HriSim()
    images = []
    for episode in t1_episodes(sim, args.layouts, args.seed)[::2]:
        sim.load(episode.spec, seed=args.seed)
        images.append(policy_image(sim))
        left = episode.spec.item(episode.answer["target_item"]).label
        print(f"{episode.meta['pair']}: {episode.meta['placement']}/{episode.meta['view']} "
              f"camera={episode.meta['camera_relation']} person-left cup={left}")
    sim.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.out, contact_sheet(images, args.columns))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
