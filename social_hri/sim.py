"""MuJoCo wrapper: loads a SceneSpec into the ABC YAM env and renders cameras."""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import abc_sim

from .scene import (
    POLICY_CAMERA,
    Avatar,
    SceneSpec,
    build_scene_xml,
    label_texture,
    load_avatar,
)

ENV_TASK = "hri"
SETTLE_STEPS = 15


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _paint_label(model: mujoco.MjModel, name: str, text: str) -> None:
    tex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, name)
    width, height, channels = int(model.tex_width[tex]), int(model.tex_height[tex]), int(model.tex_nchannel[tex])
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width - 1, height - 1], outline="black", width=6)
    draw.text((width / 2, height / 2), text, fill="black", font=_font(int(height * 0.7)), anchor="mm")
    pixels = np.asarray(image)
    if channels == 4:
        pixels = np.dstack([pixels, np.full(pixels.shape[:2], 255, np.uint8)])
    start = int(model.tex_adr[tex])
    model.tex_data[start : start + pixels.size] = pixels.ravel()


class HriSim:
    def __init__(self, width: int = 960, height: int = 720, avatar: Avatar | None = None):
        self.width, self.height = width, height
        self.avatar = avatar or load_avatar()
        self.env = None
        self.spec: SceneSpec | None = None
        self._renderer: mujoco.Renderer | None = None

    @property
    def model(self) -> mujoco.MjModel:
        return self.env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.env.data

    def load(self, spec: SceneSpec, seed: int | None = None) -> None:
        xml = build_scene_xml(spec, self.avatar)
        self._close_renderer()
        if self.env is None:
            self.env = abc_sim.make_env(
                task=ENV_TASK, scene_xml_string=xml, render_cameras=False, enable_task_randomizer=False
            )
        else:
            self.env.reload_from_xml(xml)
        self.spec = spec
        for person in spec.persons:
            if person.show_label:
                _paint_label(self.model, label_texture(person.id), person.id)
        self.env.forget_arm_state()
        self.env.reset(seed=seed, randomize=False)
        self.hold(SETTLE_STEPS)

    def state(self) -> np.ndarray:
        return np.asarray(self.env.get_state(), dtype=np.float64)

    def step(self, action: np.ndarray) -> None:
        self.env.step(np.asarray(action, dtype=np.float32), render_obs=False)

    def hold(self, steps: int) -> None:
        action = self.state()
        for _ in range(steps):
            self.step(action)

    def render(self, camera: str = POLICY_CAMERA) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def close(self) -> None:
        self._close_renderer()
        if self.env is not None:
            self.env.close()
            self.env = None
