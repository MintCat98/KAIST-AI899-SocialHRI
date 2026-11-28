"""Skill planners: turn a skill call into a trajectory of joint targets.

Layout: [left joint1..6, left gripper, right joint1..6, right gripper], gripper 1=open.
Every path is checked against the person, the table, the other arm and the other objects.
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
_AZIMUTH_OFFSETS = (0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4, 1.75, -1.75, 2.4, -2.4, math.pi)


class SkillError(Exception):
    """The skill cannot be executed as requested; the message goes back to the model."""


@dataclass(frozen=True)
class Grasp:
    """Grasp of an item kind, expressed in the item's body frame."""

    offset: tuple[float, float, float]
    tilts_deg: tuple[float, ...]
    # Direction (item frame, horizontal) the fingers must stay clear of, e.g. a mug handle.
    keep_clear: tuple[float, float] | None = None
    # Direction (item frame, horizontal) the fingers must close along, for thin objects.
    closing: tuple[float, float] | None = None
    lift: float = 0.10


# Straight-down grasps only reach about 0.9 m, so objects on a holder are lifted less.
_THIN = {"tilts_deg": (0.0, 20.0), "closing": (0.0, 1.0), "lift": 0.06}
GRASPS = {
    # Mug: fingers close across the body, around the cup axis; the handle points along -y.
    "mug": (Grasp(offset=(0.0, 0.02, 0.012), tilts_deg=(60.0, 45.0, 75.0, 30.0, 0.0), keep_clear=(0.0, -1.0)),),
    # Thin objects on a holder: straight down on the free end, closing across the long axis.
    "scissors": (Grasp(offset=(0.07, 0.003, 0.0), **_THIN),),
    "fork": (Grasp(offset=(-0.06, 0.0, 0.0), **_THIN),),
    "chopsticks": (Grasp(offset=(-0.065, 0.0, 0.0), **_THIN),),
}


@dataclass(frozen=True)
class PickPlan:
    side: str
    transit: list[np.ndarray]
    approach: list[np.ndarray]
    lift: list[np.ndarray]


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


def _rotate_xy(vector, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


def _yaw_matrix(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_angle(rot0: np.ndarray, rot1: np.ndarray) -> float:
    quat, vel = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, (rot1 @ rot0.T).ravel())
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return float(np.linalg.norm(vel))


class Skills:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.kin = {side: ArmKinematics(model, side) for side in SIDES}
        self.home = np.zeros(14)
        for side in SIDES:
            self.home[ARM[side]] = HOME_Q
            self.home[GRIP[side]] = OPEN
        self.held_side: str | None = None
        self.held_body: int | None = None
        self._commanded: np.ndarray | None = None

    def _done(self, actions: list[np.ndarray]) -> list[np.ndarray]:
        self._commanded = actions[-1].copy()
        return actions

    def _arm_q(self, state: np.ndarray, side: str) -> np.ndarray:
        """Plan from the last commanded pose when the arm is still there, so plans do not drift with servo error."""
        measured = np.asarray(state[ARM[side]], dtype=float)
        if self._commanded is not None and np.abs(self._commanded[ARM[side]] - measured).max() < 0.1:
            return self._commanded[ARM[side]].copy()
        return measured

    def sync(self, qpos: np.ndarray) -> None:
        """Give the planners the current world state (object poses, both arms)."""
        for kin in self.kin.values():
            kin.sync(qpos)

    def release(self) -> None:
        self.held_side, self.held_body, self._commanded = None, None, None

    def is_holding(self, state: np.ndarray) -> bool:
        return self.held_side is not None and float(state[GRIP[self.held_side]]) > HELD_GRIP_MIN

    # -- path helpers -----------------------------------------------------------

    def _joint_path(self, q0: np.ndarray, q1: np.ndarray) -> list[np.ndarray]:
        q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
        steps = max(3, math.ceil(np.abs(q1 - q0).max() / JOINT_STEP))
        return [q0 + s * (q1 - q0) for s in _smooth(np.linspace(0.0, 1.0, steps + 1)[1:])]

    def _line(self, side: str, q_start: np.ndarray, pos0, pos1, rot0, rot1=None) -> list[np.ndarray] | None:
        """Joint path following a straight Cartesian segment, or None if IK breaks along it."""
        kin = self.kin[side]
        rot1 = rot0 if rot1 is None else rot1
        steps = max(
            2,
            math.ceil(np.linalg.norm(np.subtract(pos1, pos0)) / CARTESIAN_STEP),
            math.ceil(_rotation_angle(rot0, rot1) / JOINT_STEP),
        )
        quat0, quat1 = np.zeros(4), np.zeros(4)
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

    def _free(self, side: str, path: list[np.ndarray], ignore: frozenset[int] = frozenset(), gripper_open: bool = True) -> bool:
        kin = self.kin[side]
        return not any(kin.collides(q, ignore, gripper_open) for q in (*path[::3], path[-1]))

    def _transit(self, side: str, q_now: np.ndarray, q_goal: np.ndarray) -> list[np.ndarray] | None:
        """Collision-free joint path to `q_goal`: direct, else along a straight tool line."""
        direct = self._joint_path(q_now, q_goal)
        if self._free(side, direct):
            return direct
        kin = self.kin[side]
        pos0, rot0 = kin.fk(q_now)
        pos1, rot1 = kin.fk(q_goal)
        line = self._line(side, q_now, pos0, pos1, rot0, rot1)
        if line is not None and np.abs(line[-1] - q_goal).max() < 0.05 and self._free(side, line):
            return line
        return None

    def _actions(self, start: np.ndarray, side: str, path: list[np.ndarray], grip: float) -> list[np.ndarray]:
        actions = []
        for q in path:
            action = start.copy()
            action[ARM[side]] = q
            action[GRIP[side]] = grip
            actions.append(action)
        return actions

    def _command(self, state: np.ndarray) -> np.ndarray:
        """Measured state turned into a command: the holding gripper keeps squeezing."""
        command = np.array(state, dtype=float)
        for side in SIDES:
            command[GRIP[side]] = CLOSED if side == self.held_side else OPEN
        return command

    @staticmethod
    def _settle(actions: list[np.ndarray]) -> list[np.ndarray]:
        return [actions[-1].copy() for _ in range(SETTLE_STEPS)]

    # -- pick ---------------------------------------------------------------------

    def plan_pick(self, state: np.ndarray, pos, yaw: float, kind: str, variant: int = 0, arm: str = "auto") -> PickPlan | None:
        """Search grasp candidates for a collision-free approach and lift. No side effects."""
        grasp = GRASPS[kind][variant]
        pos = np.asarray(pos, dtype=float)
        target = pos + [*_rotate_xy(grasp.offset[:2], yaw), grasp.offset[2]]
        clear = None if grasp.keep_clear is None else _rotate_xy(grasp.keep_clear, yaw)
        sides = [arm] if arm in SIDES else sorted(SIDES, key=lambda s: abs(self.kin[s].base_pos[1] - pos[1]))
        for side in sides:
            kin = self.kin[side]
            q_now = self._arm_q(state, side)
            toward = math.atan2(target[1] - kin.base_pos[1], target[0] - kin.base_pos[0])
            for tilt_deg in grasp.tilts_deg:
                plans = (
                    plan
                    for rot in self._grasp_rotations(grasp, yaw, clear, toward, tilt_deg)
                    if (plan := self._try_grasp(side, q_now, target, rot, grasp.lift)) is not None
                )
                if grasp.closing is None:
                    first = next(plans, None)
                    if first is not None:
                        return first
                    continue
                # Start with the wrist roll away from its centre: an in-hand rotation of the
                # object then has room in at least one direction.
                best = max(plans, key=lambda plan: abs(plan.approach[-1][5]), default=None)
                if best is not None:
                    return best
        return None

    def _grasp_rotations(self, grasp: Grasp, yaw: float, clear, toward: float, tilt_deg: float):
        """Candidate gripper orientations for one tilt, best first (lazy)."""
        tilt = math.radians(tilt_deg)
        if grasp.closing is not None:
            across = _rotate_xy(grasp.closing, yaw)
            base = math.atan2(across[1], across[0]) - math.pi / 2
            return [grasp_rotation(base + turn, tilt) for turn in (0.0, math.pi)]
        return self._clear_rotations(clear, toward, tilt_deg)

    def _clear_rotations(self, clear, toward: float, tilt_deg: float):
        for offset in _AZIMUTH_OFFSETS:
            azimuth = toward + offset
            heading = np.array([math.cos(azimuth), math.sin(azimuth)])
            closing = np.array([-heading[1], heading[0]])
            # Fingers must not land on the handle, and a leaning gripper must not come in over it.
            if clear is not None and (abs(clear @ closing) > 0.5 or (tilt_deg >= 30.0 and clear @ heading < 0.2)):
                continue
            for flip in (False, True):
                yield grasp_rotation(azimuth, math.radians(tilt_deg), flip)

    def _try_grasp(self, side: str, q_now: np.ndarray, target: np.ndarray, rot: np.ndarray, lift_by: float) -> PickPlan | None:
        kin = self.kin[side]
        grasp_at = target - rot @ PAD_CENTRE
        pre = grasp_at - PREGRASP_BACKOFF * rot[:, 2] + [0.0, 0.0, 0.02]
        q_pre = kin.solve_any(pre, rot, (q_now, *_SEEDS))
        if q_pre is None or kin.collides(q_pre):
            return None
        approach = self._line(side, q_pre, pre, grasp_at, rot)
        if approach is None or not self._free(side, approach):
            return None
        lift = self._line(side, approach[-1], grasp_at, grasp_at + [0.0, 0.0, lift_by], rot)
        if lift is None:
            return None
        transit = self._transit(side, q_now, q_pre)
        if transit is None:
            return None
        return PickPlan(side, transit, approach, lift)

    def pick(
        self,
        state: np.ndarray,
        pos,
        yaw: float,
        kind: str,
        variant: int = 0,
        arm: str = "auto",
        body: int | None = None,
    ) -> list[np.ndarray]:
        if self.held_side is not None:
            raise SkillError("already holding an object")
        if not 0 <= variant < len(GRASPS[kind]):
            raise SkillError(f"grasp_variant must be in 0..{len(GRASPS[kind]) - 1} for this object")
        plan = self.plan_pick(state, pos, yaw, kind, variant, arm)
        if plan is None:
            raise SkillError("no reachable collision-free grasp for this object")
        start, side = self._command(state), plan.side
        actions = self._actions(start, side, plan.transit, OPEN)
        actions += self._settle(actions)
        actions += self._actions(start, side, plan.approach, OPEN)
        actions += self._settle(actions)
        actions += self._actions(start, side, [plan.approach[-1]] * GRIP_STEPS, CLOSED)
        actions += self._actions(start, side, plan.lift, CLOSED)
        actions += self._settle(actions)
        self.held_side, self.held_body = side, body
        return self._done(actions)

    # -- skills on a held object ----------------------------------------------------

    def _held(self, state: np.ndarray):
        if self.held_side is None:
            raise SkillError("not holding an object")
        side = self.held_side
        q = self._arm_q(state, side)
        pos, rot = self.kin[side].fk(q)
        ignore = frozenset() if self.held_body is None else frozenset({self.held_body})
        return side, q, pos, rot, ignore

    def rotate_held(self, state: np.ndarray, delta_yaw_deg: float) -> list[np.ndarray]:
        """Rotate the held object about the vertical axis through the finger pads."""
        side, q, pos, rot, ignore = self._held(state)
        # The same final orientation can be reached turning either way; joint limits decide.
        other_way = delta_yaw_deg - math.copysign(360.0, delta_yaw_deg) if delta_yaw_deg else 0.0
        height = (pos + rot @ PAD_CENTRE)[2]
        for spot in (None, *self._wrist_spots(side, height)):
            # The wrist roll spans only 240 degrees. If the turn does not fit where the object
            # is, carry it (orientation unchanged) to a spot where the roll starts elsewhere.
            carry, start_q, start_pos = [], q, pos
            if spot is not None:
                start_pos = spot - rot @ PAD_CENTRE
                carry = self._line(side, q, pos, start_pos, rot)
                if carry is None or not self._free(side, carry, ignore, gripper_open=False):
                    continue
                start_q = carry[-1]
            for total in dict.fromkeys((delta_yaw_deg, other_way)):
                turn = self._turn(side, start_q, start_pos, rot, total, ignore)
                if turn is not None:
                    actions = self._actions(self._command(state), side, carry + turn, CLOSED)
                    return self._done(actions + self._settle(actions))
        raise SkillError("rotation is out of reach for the arm holding the object")

    def _wrist_spots(self, side: str, height: float) -> list[np.ndarray]:
        """Points around the arm base, each with a different base yaw and hence wrist-roll offset."""
        base = self.kin[side].base_pos
        mirror = 1.0 if side == "right" else -1.0
        return [
            np.array([base[0] + 0.26 * math.cos(a), base[1] + mirror * 0.26 * math.sin(a), height])
            for a in np.radians([70.0, 45.0, 85.0, 20.0, -10.0, -40.0])
        ]

    def _turn(self, side: str, q, pos, rot, total_deg: float, ignore) -> list[np.ndarray] | None:
        if abs(total_deg) < 1e-6:
            return [np.asarray(q, dtype=float)]
        pivot = pos + rot @ PAD_CENTRE
        steps = max(1, math.ceil(abs(total_deg) / 30.0))
        path, cur_q, cur_pos, cur_rot = [], q, pos, rot
        for i in range(1, steps + 1):
            nxt_rot = _yaw_matrix(math.radians(total_deg) * i / steps) @ rot
            nxt_pos = pivot - nxt_rot @ PAD_CENTRE
            segment = self._line(side, cur_q, cur_pos, nxt_pos, cur_rot, nxt_rot)
            if segment is None or not self._free(side, segment, ignore, gripper_open=False):
                return None
            path += segment
            cur_q, cur_pos, cur_rot = segment[-1], nxt_pos, nxt_rot
        return path

    def present(self, state: np.ndarray, target) -> list[np.ndarray]:
        """Carry the finger pads to `target`, keeping the object orientation (tilt relaxed only if needed)."""
        side, q, pos, rot, ignore = self._held(state)
        target = np.asarray(target, dtype=float)
        candidates = [rot]
        if np.hypot(rot[0, 2], rot[1, 2]) > 1e-6:
            heading = math.atan2(rot[1, 2], rot[0, 2])
            axis = np.array([-math.sin(heading), math.cos(heading), 0.0])
            for extra in (15.0, 30.0, -15.0, 45.0, -30.0):
                quat, mat = np.zeros(4), np.zeros(9)
                # Negative angle about this axis leans the approach further toward the heading.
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
            if carry is None or not self._free(side, rise + carry, ignore, gripper_open=False):
                continue
            actions = self._actions(self._command(state), side, rise + carry, CLOSED)
            return self._done(actions + self._settle(actions))
        raise SkillError("presentation point is out of reach for the arm holding the object")
