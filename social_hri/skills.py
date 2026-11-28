"""Skill planners: turn a skill call into a trajectory of desired joint positions.

Layout: [left joint1..6, left gripper, right joint1..6, right gripper], gripper 1=open.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .ik import SIDES, ArmKinematics

ARM = {"left": slice(0, 6), "right": slice(7, 13)}
GRIP = {"left": 6, "right": 13}
OPEN, CLOSED = 1.0, 0.0

# Slow enough for the soft position servos to track without overshooting into the object.
JOINT_STEP = 0.02  # rad per control step (~0.6 rad/s at 30 Hz)
CARTESIAN_STEP = 0.005  # m per control step on straight-line segments
GRIP_STEPS = 18
SETTLE_STEPS = 8
PREGRASP_BACKOFF = 0.09
LIFT_HEIGHT = 0.10
# A closed gripper reads above this only when something is between the fingers.
HELD_GRIP_MIN = 0.12
# Centre of the finger pads in the grasp-site frame; skills aim this point at the object.
PAD_CENTRE = np.array([0.035, 0.0, -0.02])

# Arms folded with the gripper low at the near table edge, clear of the policy camera's view.
HOME_Q = (0.0, 0.3, 0.9, -1.4, 0.0, 0.0)
_SEEDS = (
    (0.0, 1.05, 1.05, 0.0, 0.0, 0.0),
    (0.0, 1.6, 1.6, -0.6, 0.0, 0.0),
    (0.6, 1.2, 1.4, -0.3, 0.0, 0.0),
    (-0.6, 1.2, 1.4, -0.3, 0.0, 0.0),
    (0.0, 0.6, 1.2, 0.6, 0.0, 0.0),
)


class SkillError(Exception):
    """The skill cannot be executed as requested; the message goes back to the model."""


@dataclass(frozen=True)
class Grasp:
    """Grasp of an item kind, expressed in the item's body frame."""

    offset: tuple[float, float, float]
    # Direction (item frame, horizontal) the fingers must stay clear of, e.g. a mug handle.
    keep_clear: tuple[float, float] | None
    tilts_deg: tuple[float, ...]


GRASPS = {
    # Mug: fingers close across the body, around the cup axis; the handle points along -y.
    "mug": (Grasp(offset=(0.0, 0.02, 0.012), keep_clear=(0.0, -1.0), tilts_deg=(60.0, 45.0, 75.0, 30.0, 0.0)),),
}


def grasp_rotation(azimuth: float, tilt: float, flip: bool = False) -> np.ndarray:
    """Site frame whose z (approach) leans `tilt` from straight down toward `azimuth`.

    The fingers close along the site y axis, which is kept horizontal.
    """
    z = np.array([math.sin(tilt) * math.cos(azimuth), math.sin(tilt) * math.sin(azimuth), -math.cos(tilt)])
    y = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
    if flip:
        y = -y
    return np.stack([np.cross(y, z), y, z], axis=1)


def _smooth(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


class Skills:
    def __init__(self, model: mujoco.MjModel):
        self.kin = {side: ArmKinematics(model, side) for side in SIDES}
        self.home = np.zeros(14)
        for side in SIDES:
            self.home[ARM[side]] = HOME_Q
            self.home[GRIP[side]] = OPEN
        self.held_side: str | None = None

    def reset(self) -> None:
        self.held_side = None

    # -- trajectory helpers -------------------------------------------------

    def _start(self, state: np.ndarray) -> np.ndarray:
        """Measured state turned into a command: the holding gripper keeps squeezing."""
        start = np.array(state, dtype=float)
        for side in SIDES:
            start[GRIP[side]] = CLOSED if side == self.held_side else OPEN
        return start

    def _joint_move(self, start: np.ndarray, side: str, q: np.ndarray, grip: float | None = None) -> list[np.ndarray]:
        target = start.copy()
        target[ARM[side]] = q
        if grip is not None:
            target[GRIP[side]] = grip
        steps = max(3, math.ceil(np.abs(target[ARM[side]] - start[ARM[side]]).max() / JOINT_STEP))
        return [start + s * (target - start) for s in _smooth(np.linspace(0.0, 1.0, steps + 1)[1:])]

    def _hold(self, start: np.ndarray, steps: int, side: str | None = None, grip: float | None = None) -> list[np.ndarray]:
        action = start.copy()
        if side is not None and grip is not None:
            action[GRIP[side]] = grip
        return [action.copy() for _ in range(steps)]

    def _line(self, side: str, q_start: np.ndarray, pos0, pos1, rot0, rot1=None) -> list[np.ndarray] | None:
        """Joint path following a straight Cartesian segment, or None if IK breaks along it."""
        kin = self.kin[side]
        rot1 = rot0 if rot1 is None else rot1
        steps = max(2, math.ceil(np.linalg.norm(np.subtract(pos1, pos0)) / CARTESIAN_STEP))
        quat0, quat1, quat = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(quat0, rot0.ravel())
        mujoco.mju_mat2Quat(quat1, rot1.ravel())
        if quat0 @ quat1 < 0:
            quat1 = -quat1
        path, q = [], np.asarray(q_start, dtype=float)
        for s in _smooth(np.linspace(0.0, 1.0, steps + 1)[1:]):
            quat = (1 - s) * quat0 + s * quat1
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, quat / np.linalg.norm(quat))
            nxt = kin.solve(np.asarray(pos0) + s * np.subtract(pos1, pos0), rot.reshape(3, 3), q)
            if nxt is None or np.abs(nxt - q).max() > 0.35:
                return None
            path.append(nxt)
            q = nxt
        return path

    def _follow(self, start: np.ndarray, side: str, path: list[np.ndarray]) -> list[np.ndarray]:
        actions = []
        for q in path:
            action = (actions[-1] if actions else start).copy()
            action[ARM[side]] = q
            actions.append(action)
        return actions

    # -- skills -------------------------------------------------------------

    def go_home(self, state: np.ndarray) -> list[np.ndarray]:
        actions, cur = [], self._start(state)
        for side in SIDES:
            if side != self.held_side:
                actions += self._joint_move(cur, side, self.home[ARM[side]], OPEN)
                cur = actions[-1]
        return actions

    def _plan_grasp(self, side: str, q_now: np.ndarray, pos: np.ndarray, yaw: float, grasp: Grasp):
        kin = self.kin[side]
        c, s = math.cos(yaw), math.sin(yaw)
        target = pos + [c * grasp.offset[0] - s * grasp.offset[1], s * grasp.offset[0] + c * grasp.offset[1], grasp.offset[2]]
        clear = None
        if grasp.keep_clear is not None:
            clear = np.array([c * grasp.keep_clear[0] - s * grasp.keep_clear[1], s * grasp.keep_clear[0] + c * grasp.keep_clear[1]])
        toward = math.atan2(target[1] - kin.base_pos[1], target[0] - kin.base_pos[0])
        offsets = [0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4, 1.75, -1.75, 2.4, -2.4, math.pi]
        seeds = (q_now, *_SEEDS)
        for tilt_deg in grasp.tilts_deg:
            tilt = math.radians(tilt_deg)
            for offset in offsets:
                azimuth = toward + offset
                heading = np.array([math.cos(azimuth), math.sin(azimuth)])
                closing = np.array([-heading[1], heading[0]])
                # Fingers must not land on the handle, and a leaning gripper must not come in over it.
                if clear is not None and (
                    abs(clear @ closing) > 0.5 or (tilt_deg >= 30.0 and clear @ heading < 0.2)
                ):
                    continue
                for flip in (False, True):
                    rot = grasp_rotation(azimuth, tilt, flip)
                    grasp_at = target - rot @ PAD_CENTRE
                    pre = grasp_at - PREGRASP_BACKOFF * rot[:, 2] + [0.0, 0.0, 0.02]
                    q_pre = kin.solve_any(pre, rot, seeds)
                    if q_pre is None:
                        continue
                    approach = self._line(side, q_pre, pre, grasp_at, rot)
                    if approach is None:
                        continue
                    lift = self._line(side, approach[-1], grasp_at, grasp_at + [0.0, 0.0, LIFT_HEIGHT], rot)
                    if lift is not None:
                        return q_pre, approach, lift
        return None

    def pick(self, state: np.ndarray, pos, yaw: float, kind: str, variant: int = 0, arm: str = "auto") -> list[np.ndarray]:
        if self.held_side is not None:
            raise SkillError("already holding an object")
        grasps = GRASPS[kind]
        if not 0 <= variant < len(grasps):
            raise SkillError(f"grasp_variant must be in 0..{len(grasps) - 1} for this object")
        pos = np.asarray(pos, dtype=float)
        sides = [arm] if arm in SIDES else sorted(SIDES, key=lambda s: abs(self.kin[s].base_pos[1] - pos[1]))
        for side in sides:
            plan = self._plan_grasp(side, state[ARM[side]], pos, yaw, grasps[variant])
            if plan is None:
                continue
            q_pre, approach, lift = plan
            actions = self._joint_move(self._start(state), side, q_pre, OPEN)
            actions += self._hold(actions[-1], SETTLE_STEPS)
            actions += self._follow(actions[-1], side, approach)
            actions += self._hold(actions[-1], SETTLE_STEPS)
            actions += self._hold(actions[-1], GRIP_STEPS, side, CLOSED)
            actions += self._follow(actions[-1], side, lift)
            actions += self._hold(actions[-1], SETTLE_STEPS)
            self.held_side = side
            return actions
        raise SkillError("no reachable grasp for this object")

    def _held_pose(self, state: np.ndarray) -> tuple[str, ArmKinematics, np.ndarray, np.ndarray, np.ndarray]:
        if self.held_side is None:
            raise SkillError("not holding an object")
        side = self.held_side
        kin = self.kin[side]
        q = state[ARM[side]].astype(float)
        pos, rot = kin.fk(q)
        return side, kin, q, pos, rot

    def rotate_held(self, state: np.ndarray, delta_yaw_deg: float) -> list[np.ndarray]:
        """Rotate the held object about the vertical axis through the finger pads."""
        side, _, q, pos, rot = self._held_pose(state)
        actions, cur_q, cur_rot, cur_pos = [], q, rot, pos
        pivot = pos + rot @ PAD_CENTRE
        steps = max(1, math.ceil(abs(delta_yaw_deg) / 30.0))
        for _ in range(steps):
            angle = math.radians(delta_yaw_deg) / steps
            c, s = math.cos(angle), math.sin(angle)
            nxt_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ cur_rot
            nxt_pos = pivot - nxt_rot @ PAD_CENTRE
            path = self._line(side, cur_q, cur_pos, nxt_pos, cur_rot, nxt_rot)
            if path is None:
                raise SkillError("rotation is out of reach for the arm holding the object")
            path = [p for p in path for _ in range(3)]
            actions += self._follow(actions[-1] if actions else self._start(state), side, path)
            cur_q, cur_rot, cur_pos = path[-1], nxt_rot, nxt_pos
        return actions + self._hold(actions[-1], SETTLE_STEPS)

    def present(self, state: np.ndarray, target) -> list[np.ndarray]:
        """Carry the finger pads to `target`, keeping the object orientation (tilt relaxed only if needed)."""
        side, _, q, pos, rot = self._held_pose(state)
        target = np.asarray(target, dtype=float)
        heading = math.atan2(rot[1, 2], rot[0, 2]) if np.hypot(rot[0, 2], rot[1, 2]) > 1e-6 else None
        candidates = [rot]
        if heading is not None:
            axis = np.array([-math.sin(heading), math.cos(heading), 0.0])
            for extra in (15.0, 30.0, -15.0, 45.0, -30.0):
                quat, mat = np.zeros(4), np.zeros(9)
                mujoco.mju_axisAngle2Quat(quat, axis, -math.radians(extra))
                mujoco.mju_quat2Mat(mat, quat)
                candidates.append(mat.reshape(3, 3) @ rot)
        for final_rot in candidates:
            goal = target - final_rot @ PAD_CENTRE
            rise_to = np.array([pos[0], pos[1], max(pos[2], goal[2])])
            rise = self._line(side, q, pos, rise_to, rot) if rise_to[2] - pos[2] > 1e-3 else []
            if rise is None:
                continue
            carry = self._line(side, rise[-1] if rise else q, rise_to, goal, rot, final_rot)
            if carry is None:
                continue
            actions = self._follow(self._start(state), side, rise + carry)
            return actions + self._hold(actions[-1], SETTLE_STEPS)
        raise SkillError("presentation point is out of reach for the arm holding the object")

    def is_holding(self, state: np.ndarray) -> bool:
        return self.held_side is not None and float(state[GRIP[self.held_side]]) > HELD_GRIP_MIN
