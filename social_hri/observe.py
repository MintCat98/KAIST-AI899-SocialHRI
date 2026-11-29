"""Camera helpers for building layouts: projection and occlusion test."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .scene import Camera, SceneSpec, item_body

_VISUAL_GROUPS = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
# Point above an item that must stay in frame with it, so the whole item is seen with room to spare.
_ITEM_TOP = 0.085


def project(camera: Camera, points, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel coordinates (N, 2) and depth along the view axis (N,)."""
    right, up, forward = camera.axes()
    rel = np.atleast_2d(np.asarray(points, dtype=float)) - np.asarray(camera.pos)
    depth = rel @ forward
    focal = 0.5 * height / math.tan(math.radians(camera.fovy) / 2)
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    u = width / 2 + focal * (rel @ right) / safe
    v = height / 2 - focal * (rel @ up) / safe
    return np.stack([u, v], axis=1), depth


def is_visible(model: mujoco.MjModel, data: mujoco.MjData, camera: Camera, point, body: str) -> bool:
    """True when the first visual surface on the ray camera->point belongs to `body`."""
    origin = np.asarray(camera.pos, dtype=float)
    ray = np.asarray(point, dtype=float) - origin
    dist = float(np.linalg.norm(ray))
    geom = np.zeros(1, dtype=np.int32)
    hit = mujoco.mj_ray(model, data, origin, ray / dist, _VISUAL_GROUPS, 1, -1, geom)
    if hit < 0 or hit >= dist - 0.01:
        return True
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom[0]])) == body


def _body_pos(model, data, name: str) -> np.ndarray:
    return data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()


def items_in_view(model, data, spec: SceneSpec, camera: Camera, width: int, height: int, margin: int = 30) -> bool:
    """Every item is unoccluded and inside the frame with a margin."""
    for item in spec.items:
        centre = _body_pos(model, data, item_body(item.name))
        pixel, depth = project(camera, centre + [0.0, 0.0, _ITEM_TOP], width, height)
        inside = margin <= pixel[0, 0] <= width - margin and 2 * margin <= pixel[0, 1] <= height - margin
        if depth[0] <= 0 or not inside or not is_visible(model, data, camera, centre, item_body(item.name)):
            return False
    return True
