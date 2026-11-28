"""Download the YCB scissors and fork (Google 16k scans) and align them for the HRI scenes.

    uv run python scripts/hri/prepare_ycb.py

Each mesh is rotated so that x is the long axis with the handle at -x, z is the thin axis,
and the origin is the centre of the bounding box. Output (not tracked in git):
abc_sim/models/assets/hri_ycb/<name>/{textured.obj, texture_map.png, meta.json}
"""

from __future__ import annotations

import argparse
import itertools
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASE_URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google"
# Which end is the handle: the wider end for scissors (finger loops), the narrower for a fork.
OBJECTS = {"scissors": ("037_scissors", "wide"), "fork": ("030_fork", "narrow")}


def fetch(ycb_name: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{ycb_name}_google_16k.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/{archive.name}", archive)
    folder = cache / ycb_name
    if not folder.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(cache, filter="data")
    return folder / "google_16k"


def align(vertices: np.ndarray, handle_end: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and offset mapping scan coordinates to the aligned frame (x' = R @ (x - offset))."""
    centred = vertices - vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    rot = axes.copy()
    if np.linalg.det(rot) < 0:
        rot[2] *= -1
    local = centred @ rot.T
    length = np.ptp(local[:, 0])
    low = np.ptp(local[local[:, 0] < local[:, 0].min() + 0.25 * length, 1])
    high = np.ptp(local[local[:, 0] > local[:, 0].max() - 0.25 * length, 1])
    handle_is_low = (low > high) if handle_end == "wide" else (low < high)
    if not handle_is_low:
        rot = np.diag([-1.0, -1.0, 1.0]) @ rot
    local = centred @ rot.T
    centre = (local.max(axis=0) + local.min(axis=0)) / 2
    return rot, vertices.mean(axis=0) + rot.T @ centre


def convert(source: Path, out: Path, handle_end: str) -> dict:
    lines = (source / "textured.obj").read_text().splitlines()
    vertices = np.array([[float(v) for v in line.split()[1:4]] for line in lines if line.startswith("v ")])
    rot, offset = align(vertices, handle_end)
    aligned, rows = (vertices - offset) @ rot.T, []
    index = 0
    for line in lines:
        if line.startswith("v "):
            rows.append("v {:.6f} {:.6f} {:.6f}".format(*aligned[index]))
            index += 1
        elif line.startswith("vn "):
            rows.append("vn {:.5f} {:.5f} {:.5f}".format(*(rot @ [float(v) for v in line.split()[1:4]])))
        elif line.startswith(("vt ", "f ")):
            rows.append(line)
    out.mkdir(parents=True, exist_ok=True)
    (out / "textured.obj").write_text("\n".join(rows) + "\n")
    (out / "texture_map.png").write_bytes((source / "texture_map.png").read_bytes())

    # Width profile along the long axis, used to place collision boxes and grasp points.
    edges = np.linspace(aligned[:, 0].min(), aligned[:, 0].max(), 11)
    profile = []
    for lo, hi in itertools.pairwise(edges):
        part = aligned[(aligned[:, 0] >= lo) & (aligned[:, 0] <= hi)]
        profile.append([round(float((lo + hi) / 2), 4), round(float(part[:, 1].min()), 4), round(float(part[:, 1].max()), 4)])
    meta = {
        "source": f"{BASE_URL}/{source.parent.name}_google_16k.tgz",
        "license": "YCB Object and Model Set; see the YCB download page for terms",
        "frame": "x: long axis with the handle at -x, z: thin axis, origin: bounding-box centre",
        "half_extent": [round(float(v), 4) for v in (aligned.max(axis=0) - aligned.min(axis=0)) / 2],
        "width_profile": profile,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=REPO / "cache" / "hri" / "ycb")
    parser.add_argument("--out", type=Path, default=REPO / "abc_sim" / "models" / "assets" / "hri_ycb")
    args = parser.parse_args()
    for name, (ycb_name, handle_end) in OBJECTS.items():
        meta = convert(fetch(ycb_name, args.cache), args.out / name, handle_end)
        print(f"{name}: half extent {meta['half_extent']} -> {args.out / name}")


if __name__ == "__main__":
    main()
