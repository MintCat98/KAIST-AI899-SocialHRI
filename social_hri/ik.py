"""Damped least-squares IK for one YAM arm, targeting `{side}_grasp_site`."""

from __future__ import annotations

import mujoco
import numpy as np

ARM_DOF = 6
SIDES = ("left", "right")


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) rotating `current` onto `target`."""
    quat, vel = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, (target @ current.T).ravel())
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


class ArmKinematics:
    """Kinematics on a private MjData, so solving never disturbs the simulation."""

    def __init__(self, model: mujoco.MjModel, side: str):
        self.model, self.side = model, side
        self.data = mujoco.MjData(model)
        joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{i}") for i in range(1, 7)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in joints])
        self.dadr = np.array([model.jnt_dofadr[j] for j in joints])
        self.lower = np.array([model.jnt_range[j, 0] for j in joints])
        self.upper = np.array([model.jnt_range[j, 1] for j in joints])
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_grasp_site")
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_arm")
        self.base_pos = model.body_pos[base].copy()
        self._arm_bodies = {b for b in range(model.nbody) if self._descends_from(b, base)}
        fingers = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{f}_finger") for f in ("left", "right")]
        self._finger_qadr = np.array([model.jnt_qposadr[j] for j in fingers])
        self._finger_open = np.array([model.jnt_range[fingers[0], 1], model.jnt_range[fingers[1], 0]])

    def _descends_from(self, body: int, root: int) -> bool:
        while body > 0:
            if body == root:
                return True
            body = self.model.body_parentid[body]
        return False

    def sync(self, qpos: np.ndarray) -> None:
        """Copy the world state (objects, other arm) used for collision checks."""
        self.data.qpos[:] = qpos

    def collides(self, q: np.ndarray, ignore: frozenset[int] = frozenset(), gripper_open: bool = True) -> bool:
        """True if this arm at `q` touches anything outside itself (other than `ignore` bodies)."""
        self.data.qpos[self.qadr] = q
        if gripper_open:
            self.data.qpos[self._finger_qadr] = self._finger_open
        mujoco.mj_fwdPosition(self.model, self.data)
        for contact in self.data.contact[: self.data.ncon]:
            b1, b2 = int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2])
            mine1, mine2 = b1 in self._arm_bodies, b2 in self._arm_bodies
            if mine1 != mine2 and (b2 if mine1 else b1) not in ignore:
                return True
        return False

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        seed: np.ndarray,
        *,
        iterations: int = 200,
        damping: float = 0.05,
        pos_tol: float = 2e-3,
        rot_tol: float = 2e-2,
        margin: float = 0.02,
    ) -> np.ndarray | None:
        """Joint angles reaching the pose, or None when it does not converge within limits."""
        q = np.clip(np.asarray(seed, dtype=float), self.lower + margin, self.upper - margin)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iterations):
            cur_pos, cur_rot = self.fk(q)
            err = np.concatenate([pos - cur_pos, rotation_error(cur_rot, rot)])
            if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
                return q
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), err)
            scale = min(1.0, 0.3 / (np.abs(step).max() + 1e-9))
            q = np.clip(q + scale * step, self.lower + margin, self.upper - margin)
        return None

    def track(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        seed: np.ndarray,
        *,
        iterations: int = 20,
        damping: float = 0.05,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
    ) -> tuple[bool, np.ndarray]:
        """Best-effort IK for following a moving target: the last iterate is returned even without convergence."""
        q = np.clip(np.asarray(seed, dtype=float), self.lower, self.upper)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iterations):
            cur_pos, cur_rot = self.fk(q)
            err = np.concatenate([pos - cur_pos, rotation_error(cur_rot, rot)])
            if np.linalg.norm(err[:3]) < pos_tol and np.linalg.norm(err[3:]) < rot_tol:
                return True, q
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jac = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), err)
            scale = min(1.0, 0.3 / (np.abs(step).max() + 1e-9))
            q = np.clip(q + scale * step, self.lower, self.upper)
        return False, q

    def solve_any(self, pos: np.ndarray, rot: np.ndarray, seeds) -> np.ndarray | None:
        for seed in seeds:
            q = self.solve(pos, rot, seed)
            if q is not None:
                return q
        return None


def top_down(yaw: float) -> np.ndarray:
    """Grasp-site rotation pointing straight down, with the site x axis at `yaw` in the table plane."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], axis=1)
