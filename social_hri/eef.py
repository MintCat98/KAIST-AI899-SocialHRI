"""End-effector control: 14-D Cartesian targets followed by per-step IK.

Same interface as `control_interface="eef_pos"` in robocurve/inspect-robots-yam (MIT), whose
`kinematics.py` and motion report this module follows, so one agent policy drives rig and sim.

Layout per arm: x, y, z, yaw, pitch, roll, gripper. Positions are the finger-pad centre in that
arm's base frame; angles are relative to the orientation the arm had at reset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from inspect_robots.spaces import ActionSemantics, Box, StateField, StateSpec

from .ik import SIDES, ArmKinematics, rotation_error
from .skills import _SEEDS, GRIP, GRIP_STEPS, HOME_Q, PAD_CENTRE

EEF_PARTS = ("x", "y", "z", "yaw", "pitch", "roll", "gripper")
EEF_LABELS = tuple(f"{side}_{part}" for side in SIDES for part in EEF_PARTS)
EEF_STATE = "eef_state"

# Action box per arm, in its base frame. It contains every pose the scripted solutions use
# (scripts/hri/scan_eef_box.py) with some room; y is mirrored because each arm works toward the
# middle of the table. z stops 3 cm above the table top, which lies at z = -0.01.
_LOW = {"left": (0.0, -0.50, 0.02, -np.pi, -1.2, -0.8, 0.0), "right": (0.0, -0.25, 0.02, -np.pi, -1.2, -0.8, 0.0)}
_HIGH = {"left": (0.55, 0.25, 0.40, np.pi, 0.6, 0.8, 1.0), "right": (0.55, 0.50, 0.40, np.pi, 0.6, 0.8, 1.0)}
EEF_LOW = np.array([v for side in SIDES for v in _LOW[side]])
EEF_HIGH = np.array([v for side in SIDES for v in _HIGH[side]])

DOCS = """\
Two identical 6-DoF arms, prefixed left_ and right_, each with a parallel-jaw gripper, controlled \
by Cartesian end-effector targets. Each arm's targets are in that arm's own base frame: +x points \
forward out of the base across the table, +y left, +z up. The two frames are parallel and the left \
base sits 0.62 m to the left of the right base, so a point at (x, y, z) for the right arm is at \
(x, y - 0.62, z) for the left arm. The table top is at z = -0.01 in both frames and its near edge \
is at x = 0.05.
- left_x / right_x, left_y / right_y, left_z / right_z: grasp-point position in meters in the \
arm's base frame (the grasp point sits between the finger pads).
- left_yaw / right_yaw: tool rotation in radians about vertical, relative to the trial's start \
orientation; 0 keeps the start orientation and positive turns counterclockwise seen from above.
- left_pitch / right_pitch, left_roll / right_roll: tool tilt in radians, also relative to the \
trial's start orientation. Positive pitch tips the tool forward (+x at yaw 0), positive roll toward \
the arm's left (+y at yaw 0). At the start the tool leans 0.77 rad forward of straight down, so \
pitch = -0.77 points the gripper straight down. The fingers close along the arm's y axis at yaw 0.
- left_gripper / right_gripper: 0 is fully closed, 1 is fully open (about 9.5 cm between the jaws). \
A gripper commanded to 0 that reads clearly above 0 is squeezing something.
Reach: pointing straight down, the \
grasp point cannot rise above about z = 0.2 (z = 0.1 at x = 0.45); a tool pitched forward reaches \
higher, up to z = 0.35 at pitch 0 and the top of the box at pitch 0.3.
Cameras: scene is an external view of the table and the people, placed differently from scene to \
scene; top is fixed to the robot above the arm bases and looks down at the table; left_wrist and \
right_wrist ride on the grippers and look along the fingers.
An inverse-kinematics layer converts targets into joint motion; unreachable or awkward targets may \
be tracked slowly or held, so prefer modest steps and re-check the observation after each motion.
After each motion the observation carries a motion report per arm: whether the controller could \
pose the gripper at the target (and which joints sit on a limit), whether the move was still \
catching up when it ended, and how far the arm sits behind its command. Trust it over guesses \
about why a move fell short; a target the controller cannot pose must be changed, not re-sent."""


def action_space() -> Box:
    max_step = [None] * len(EEF_LABELS)
    for side in SIDES:
        max_step[GRIP[side]] = 1.0 / GRIP_STEPS
    return Box(
        shape=(len(EEF_LABELS),),
        low=EEF_LOW,
        high=EEF_HIGH,
        semantics=ActionSemantics(
            control_mode="eef_abs_pose",
            rotation_repr="none",
            gripper="continuous",
            frame="base",
            dim_labels=EEF_LABELS,
            max_step=tuple(max_step),
        ),
    )


def state_spec() -> StateSpec:
    size = (len(EEF_LABELS),)
    return StateSpec((StateField(EEF_STATE, size, "m+rad+normalized"), StateField("joint_pos", size, "rad")))

# Backstop against IK branch jumps; ordinary moves are slower (the agent interpolates them).
JOINT_STEP_LIMIT = 0.05  # rad per control step
RESYNC_THRESHOLD = 0.35  # rad between command and measurement before the command is re-seeded
_ON_LIMIT = 1e-3
_UNREACHABLE = (0.01, 0.1)  # m, rad between the target and the IK solution
_BEHIND = 0.02  # m between the command and the measured pose


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry_forward(a: float) -> np.ndarray:
    # About -y, so positive pitch tips a downward tool toward +x.
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def relative_rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return _rz(yaw) @ _ry_forward(pitch) @ _rx(roll)


def relative_angles(rot: np.ndarray) -> tuple[float, float, float]:
    """Inverse of `relative_rotation`; singular only at |pitch| = pi/2."""
    pitch = float(np.arcsin(np.clip(rot[2, 0], -1.0, 1.0)))
    return float(np.arctan2(rot[1, 0], rot[0, 0])), pitch, float(np.arctan2(rot[2, 1], rot[2, 2]))


def _pose_error(pos0, rot0, pos1, rot1) -> tuple[float, float]:
    return float(np.linalg.norm(pos1 - pos0)), float(np.linalg.norm(rotation_error(rot0, rot1)))


@dataclass
class Window:
    """What happened to one arm since the last finished move."""

    steps: int = 0
    resync_steps: int = 0
    nonconverged_steps: int = 0
    last: dict = field(default_factory=dict)


class ArmTracker:
    """One arm's reference orientation, command state and diagnostics."""

    def __init__(self, kin: ArmKinematics):
        self.kin = kin
        self.q_cmd = np.zeros(6)
        self.reference = np.eye(3)
        self.window = Window()

    def reset(self, q: np.ndarray) -> None:
        self.q_cmd = np.asarray(q, dtype=float).copy()
        self.reference = self.kin.fk(self.q_cmd)[1]
        self.window = Window()

    def _pad(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, rot = self.kin.fk(q)
        return pos + rot @ PAD_CENTRE, rot

    def observe(self, q: np.ndarray, gripper: float) -> np.ndarray:
        pad, rot = self._pad(q)
        return np.array([*(pad - self.kin.base_pos), *relative_angles(rot @ self.reference.T), gripper])

    def _target(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rot = relative_rotation(*values[3:6]) @ self.reference
        return self.kin.base_pos + values[:3], rot

    def solve(self, values: np.ndarray, q_measured: np.ndarray) -> np.ndarray:
        """Joint command for this step toward the 6-D pose target."""
        values, q_measured = np.asarray(values, dtype=float), np.asarray(q_measured, dtype=float)
        resynced = bool(np.abs(self.q_cmd - q_measured).max() > RESYNC_THRESHOLD)
        if resynced:
            self.q_cmd = np.clip(q_measured, self.kin.lower, self.kin.upper)
        pad, rot = self._target(values)
        site = pad - rot @ PAD_CENTRE
        converged, solution = self.kin.track(site, rot, self.q_cmd)
        if not converged:
            # A few iterations from the last command found nothing. Left to itself the solver then
            # trades position for orientation a little more every step and winds the arm into a
            # pose it cannot leave. Solve to the end instead, from here and from the standard poses,
            # and take the answer nearest the arm; accepting only nearby answers left the arm unable
            # to get back home from some poses. A target no start reaches cannot be held at all,
            # and the arm stays where it is.
            found = [q for seed in (self.q_cmd, HOME_Q, *_SEEDS) if (q := self.kin.solve(site, rot, seed)) is not None]
            converged = bool(found)
            solution = min(found, key=lambda q: np.abs(q - self.q_cmd).max()) if found else self.q_cmd.copy()
        delta = solution - self.q_cmd
        self.q_cmd = self.q_cmd + np.clip(delta, -JOINT_STEP_LIMIT, JOINT_STEP_LIMIT)
        window = self.window
        window.steps += 1
        window.resync_steps += resynced
        window.nonconverged_steps += not converged
        window.last = {
            "target": (pad, rot),
            "solution": solution,
            "rate_limited": bool(np.abs(delta).max() > JOINT_STEP_LIMIT),
        }
        return self.q_cmd.copy()

    def record(self, q_measured: np.ndarray) -> dict | None:
        """Diagnosis of the moves since the last finished one, against the joints read afterwards."""
        window, last = self.window, self.window.last
        if not last:
            return None
        target = last["target"]
        solution_m, solution_rad = _pose_error(*target, *self._pad(last["solution"]))
        command_m, command_rad = _pose_error(*target, *self._pad(self.q_cmd))
        tracking_m, tracking_rad = _pose_error(*self._pad(self.q_cmd), *self._pad(np.asarray(q_measured, dtype=float)))
        solution = last["solution"]
        on_limit = (solution <= self.kin.lower + _ON_LIMIT) | (solution >= self.kin.upper - _ON_LIMIT)
        limited = tuple(f"{self.kin.side}_j{i}" for i in np.flatnonzero(on_limit))
        if solution_m > _UNREACHABLE[0] or solution_rad > _UNREACHABLE[1]:
            cause = "unreachable"
        elif last["rate_limited"]:
            cause = "unfinished"
        elif tracking_m > _BEHIND:
            cause = "behind"
        else:
            cause = "on_target"
        return {
            "cause": cause,
            "steps": window.steps,
            "resync_steps": window.resync_steps,
            "nonconverged_steps": window.nonconverged_steps,
            "limited_joints": limited,
            "rate_limited": last["rate_limited"],
            "solution_error_m": round(solution_m, 4),
            "solution_error_rad": round(solution_rad, 4),
            "command_error_m": round(command_m, 4),
            "command_error_rad": round(command_rad, 4),
            "tracking_error_m": round(tracking_m, 4),
            "tracking_error_rad": round(tracking_rad, 4),
        }


def _line(side: str, record: dict) -> str:
    joints = ", ".join(record["limited_joints"])
    cause = record["cause"]
    if cause == "unreachable":
        text = (
            f"the controller cannot pose the gripper closer than {record['solution_error_m'] * 100:.1f} cm / "
            f"{record['solution_error_rad']:.2f} rad to the target"
            + (f" ({joints} on a joint limit)" if joints else "")
            + "; change the target rather than re-sending it"
        )
    elif cause == "unfinished":
        text = (
            f"the command was still catching up when the move ended, {record['command_error_m'] * 100:.1f} cm / "
            f"{record['command_error_rad']:.2f} rad short of the target; re-issue the target to continue"
        )
    elif cause == "behind":
        text = f"the arm sits {record['tracking_error_m'] * 100:.1f} cm behind its command: contact, load, or sag"
    else:
        text = "on target" + (f"; {joints} on a joint limit" if joints else "")
    if record["resync_steps"]:
        text += "; the command reference was re-synced to the measured pose"
    return f"motion report ({side} arm): {text}."


def motion_report(trackers: dict[str, ArmTracker], measured: dict[str, np.ndarray], complete: bool) -> dict:
    """`observation.extra["motion_report"]` in the shape the agent policy renders."""
    arms = {side: record for side in SIDES if (record := trackers[side].record(measured[side])) is not None}
    return {
        "interface": "eef_pos",
        "complete": complete,
        "arms": arms,
        "lines": [_line(side, record) for side, record in arms.items()],
    }
