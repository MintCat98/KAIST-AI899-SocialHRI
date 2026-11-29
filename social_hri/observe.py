"""Policy-image helpers: projection, occlusion test and neutral ID overlay."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scene import POLICY_CAMERA, Camera, SceneSpec, item_body

_VISUAL_GROUPS = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
_ITEM_TAG_HEIGHT = 0.085


@dataclass(frozen=True)
class LiveCamera:
    """Where a camera of the loaded model is right now; stands in for `Camera` in `project`."""

    pos: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    fovy: float

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.right, self.up, self.forward


def live_camera(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> LiveCamera:
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    # A MuJoCo camera looks along its -z axis with x to the right and y up.
    axes = data.cam_xmat[index].reshape(3, 3)
    return LiveCamera(data.cam_xpos[index].copy(), axes[:, 0].copy(), axes[:, 1].copy(), -axes[:, 2], float(model.cam_fovy[index]))


def project(camera: Camera | LiveCamera, points, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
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


def tag_anchors(model, data, spec: SceneSpec) -> list[tuple[str, np.ndarray, str]]:
    """(text, world anchor, owning body) for every object ID drawn on the policy image.

    People are identified by the letter plate on their chest, which is part of the scene.
    """
    tags = []
    for item in spec.items:
        if item.label:
            anchor = _body_pos(model, data, item_body(item.name)) + [0.0, 0.0, _ITEM_TAG_HEIGHT]
            tags.append((item.label, anchor, item_body(item.name)))
    return tags


def items_in_view(model, data, spec: SceneSpec, camera: Camera, width: int, height: int, margin: int = 30) -> bool:
    """Every labelled item is unoccluded and its tag fits inside the frame."""
    for item in spec.items:
        centre = _body_pos(model, data, item_body(item.name))
        pixel, depth = project(camera, centre + [0.0, 0.0, _ITEM_TAG_HEIGHT], width, height)
        inside = margin <= pixel[0, 0] <= width - margin and 2 * margin <= pixel[0, 1] <= height - margin
        if depth[0] <= 0 or not inside or not is_visible(model, data, camera, centre, item_body(item.name)):
            return False
    return True


def draw_tags(image: np.ndarray, camera: Camera | LiveCamera, tags) -> np.ndarray:
    height, width = image.shape[:2]
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(16, height // 26))
    for text, anchor, _ in tags:
        pixel, depth = project(camera, anchor, width, height)
        if depth[0] <= 0:
            continue
        x, y = float(pixel[0, 0]), float(pixel[0, 1])
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        half_w, half_h = (right - left) / 2 + 7, (bottom - top) / 2 + 6
        centre_y = y - half_h - 10
        draw.line([(x, y), (x, centre_y)], fill=(0, 0, 0), width=2)
        draw.rounded_rectangle(
            [x - half_w, centre_y - half_h, x + half_w, centre_y + half_h], radius=5, fill=(255, 255, 255),
            outline=(0, 0, 0), width=2,
        )
        draw.text((x, centre_y), text, fill=(0, 0, 0), font=font, anchor="mm")
    return np.asarray(canvas)


def policy_image(sim, camera: str = POLICY_CAMERA) -> np.ndarray:
    """Camera RGB with the neutral IDs drawn on top; every view a model can ask for carries them."""
    view = sim.spec.camera if camera == POLICY_CAMERA else live_camera(sim.model, sim.data, camera)
    return draw_tags(sim.render(camera), view, tag_anchors(sim.model, sim.data, sim.spec))
