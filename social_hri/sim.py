"""MuJoCo wrapper: loads a SceneSpec into the ABC YAM env and renders cameras."""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import abc_sim

from .ik import SIDES
from .scene import (
    POLICY_CAMERA,
    Avatar,
    SceneSpec,
    build_scene_xml,
    item_body,
    label_texture,
    load_avatar,
    person_site,
)
from .skills import ARM, GRIP, SkillError, Skills

ENV_TASK = "hri"
_FINGER_OPEN = 0.0475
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
        self._avatars = {"receive": avatar or load_avatar()}
        self.env = None
        self.spec: SceneSpec | None = None
        self.skills: Skills | None = None
        self._renderer: mujoco.Renderer | None = None

    def avatar(self, pose: str = "receive") -> Avatar:
        if pose not in self._avatars:
            self._avatars[pose] = load_avatar(pose=pose)
        return self._avatars[pose]

    @property
    def model(self) -> mujoco.MjModel:
        return self.env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.env.data

    def load(self, spec: SceneSpec, seed: int | None = None) -> None:
        xml = build_scene_xml(spec, self.avatar(spec.pose))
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
        self.skills = Skills(self.model)
        self._set_arm_state(self.skills.home)
        self.hold(SETTLE_STEPS)

    def _set_arm_state(self, state: np.ndarray) -> None:
        """Teleport both arms (used only at reset)."""
        model, data = self.model, self.data
        for side in SIDES:
            data.qpos[self.skills.kin[side].qadr] = state[ARM[side]]
            for finger, sign in (("left_finger", 1.0), ("right_finger", -1.0)):
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{finger}")
                data.qpos[model.jnt_qposadr[joint]] = sign * state[GRIP[side]] * _FINGER_OPEN
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    def item_pose(self, name: str) -> tuple[np.ndarray, float]:
        """World position and yaw of an item body."""
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, item_body(name))
        rot = self.data.xmat[body].reshape(3, 3)
        return self.data.xpos[body].copy(), float(np.arctan2(rot[1, 0], rot[0, 0]))

    def can_pick(self, name: str) -> bool:
        """Whether a collision-free pick of the item exists from the current state."""
        self.skills.sync(self.data.qpos)
        pos, yaw = self.item_pose(name)
        return self.skills.plan_pick(self.state(), pos, yaw, self.spec.item(name).kind) is not None

    def can_run(self, name: str, rotate_deg: float = 0.0, person_id: str | None = None) -> bool:
        """Plan pick -> rotate -> present without executing; True if every step has a plan."""
        skills = self.skills
        skills.release()
        skills.sync(self.data.qpos)
        pos, yaw = self.item_pose(name)
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, item_body(name))
        try:
            actions = skills.pick(self.state(), pos, yaw, self.spec.item(name).kind, body=body)
            if rotate_deg:
                actions = skills.rotate_held(actions[-1], rotate_deg)
            if person_id is not None:
                site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, person_site(person_id, "present"))
                skills.present(actions[-1], self.data.site_xpos[site].copy())
            return True
        except SkillError:
            return False
        finally:
            skills.release()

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

    def render_depth(self, camera: str = POLICY_CAMERA) -> np.ndarray:
        """Metric depth image (m) of a camera."""
        self.render(camera)
        self._renderer.enable_depth_rendering()
        depth = self._renderer.render().astype(np.float64)
        self._renderer.disable_depth_rendering()
        return depth

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def close(self) -> None:
        self._close_renderer()
        if self.env is not None:
            self.env.close()
            self.env = None
