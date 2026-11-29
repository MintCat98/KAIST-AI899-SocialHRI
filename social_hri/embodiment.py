"""Inspect Robots embodiment for the Social-HRI MuJoCo scenes.

Two control interfaces on the same arms, as in inspect-robots-yam: ``eef`` takes Cartesian
end-effector targets and is what a model drives; ``joints`` takes joint targets and offers the
skill tools, for the scripted baseline. The physical trace needed for grading is written to
``StepResult.info`` in both.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import imageio.v3 as iio
import mujoco
import numpy as np
from inspect_robots import Tool, ToolLibrary, ToolResult
from inspect_robots.embodiment import (
    AUTO_RESET,
    PRIVILEGED_SUCCESS,
    RENDERABLE,
    RESETTABLE,
    SEEDABLE,
    EmbodimentInfo,
)
from inspect_robots.scene import Scene
from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace
from inspect_robots.types import Action, ActionChunk, Observation, StepResult

from . import eef
from .ik import SIDES
from .observe import policy_image
from .scene import POLICY_CAMERA, item_body, item_site, person_body, person_site
from .sim import HriSim
from .skills import ARM, GRIP, PAD_CENTRE, SETTLE_STEPS, SkillError
from .tasks import Episode

CONTROLS = ("eef", "joints")
CAMERAS = ("scene", "wrist", "top")
_WRIST_CAMERA = {"left": "left", "right": "right"}
# Camera names a model sees in eef control -> cameras of the scene.
EEF_CAMERAS = {"scene": POLICY_CAMERA, "top": "top", "left_wrist": "left", "right_wrist": "right"}
_JOINT_LABELS = tuple(f"{side}_{name}" for side in SIDES for name in (*[f"joint{i}" for i in range(1, 7)], "gripper"))


class _LazyImages(Mapping):
    """Renders a camera only when the policy reads it, while the sim is still at that step."""

    def __init__(self, renderers: dict):
        self._renderers = renderers
        self._cache: dict[str, np.ndarray] = {}

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = self._renderers[name]()
        return self._cache[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._renderers)

    def __len__(self) -> int:
        return len(self._renderers)


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


class HriEmbodiment:
    def __init__(
        self,
        episodes: Iterable[Episode],
        *,
        sim: HriSim | None = None,
        control: str = "joints",
        arm: str = "auto",
        video_every: int = 3,
    ):
        if control not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")
        self.sim = sim or HriSim()
        self.control = control
        self.episodes = {episode.id: episode for episode in episodes}
        self.arm = arm
        self.video_every = video_every
        self.episode: Episode | None = None
        self.frames: list[np.ndarray] = []
        self.skill_calls: list[dict] = []
        self._t = 0
        self._rest_height: dict[str, float] = {}
        self._finger_bodies: dict[int, tuple[str, str]] = {}
        self._person_bodies: dict[int, str] = {}
        self._person_sites: dict[str, dict] = {}
        self._item_sites: dict[str, dict] = {}
        self._item_bodies: dict[int, str] = {}
        self._trackers: dict[str, eef.ArmTracker] = {}
        self._gripper_cmd = {side: 1.0 for side in SIDES}

        if control == "eef":
            action_space = eef.action_space()
            observation_space = ObservationSpace(
                cameras=tuple(CameraSpec(name, self.sim.height, self.sim.width) for name in EEF_CAMERAS),
                state=eef.state_spec(),
            )
            name, docs = "yam-social-hri-eef", eef.DOCS
        else:
            low = np.array([-3.2] * 6 + [0.0] + [-3.2] * 6 + [0.0])
            high = np.array([3.7] * 6 + [1.0] + [3.7] * 6 + [1.0])
            action_space = Box(
                shape=(14,),
                low=low,
                high=high,
                semantics=ActionSemantics(control_mode="joint_pos", gripper="continuous", dim_labels=_JOINT_LABELS),
            )
            observation_space = ObservationSpace(
                cameras=tuple(CameraSpec(name, self.sim.height, self.sim.width) for name in CAMERAS),
                state_keys=frozenset({"joint_pos", "holding"}),
            )
            name = "yam-social-hri"
            docs = "Bimanual I2RT YAM at a table with a standing person; driven through pick/rotate_held/present."
        self.info = EmbodimentInfo(
            name=name,
            action_space=action_space,
            observation_space=observation_space,
            control_hz=1.0 / 0.034,
            is_simulated=True,
            capabilities=frozenset({SEEDABLE, RESETTABLE, AUTO_RESET, PRIVILEGED_SUCCESS, RENDERABLE}),
            morphology="i2rt-yam-bimanual",
            docs=docs,
        )

    # -- Embodiment protocol --------------------------------------------------

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        self.episode = self.episodes[scene.id]
        self.sim.load(self.episode.spec, seed=seed)
        self._t = 0
        self.frames, self.skill_calls = [], []
        self._index_bodies()
        self._rest_height = {item.name: float(self._item_pose(item.name)[0][2]) for item in self.episode.spec.items}
        self._item_sites = {
            item.name: {
                which: item_site(item.name, which)
                for which in ("handle", "tip")
                if mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_SITE, item_site(item.name, which)) >= 0
            }
            for item in self.episode.spec.items
        }
        self._person_sites = {
            person.id: {which: self._site(person_site(person.id, which)) for which in ("palm", "present")}
            for person in self.episode.spec.persons
        }
        state = self.sim.state()
        self._gripper_cmd = {side: float(state[GRIP[side]]) for side in SIDES}
        # The pose held after loading is the command, and its orientation is the zero of yaw/pitch/roll.
        self._trackers = {side: eef.ArmTracker(self.sim.skills.kin[side]) for side in SIDES}
        for side in SIDES:
            self._trackers[side].reset(state[ARM[side]])
        return self._observe(scene.instruction)

    def step(self, action: Action) -> StepResult:
        data = np.asarray(action.data, dtype=np.float64)
        self._gripper_cmd = {side: float(data[GRIP[side]]) for side in SIDES}
        extra = self._step_eef(data, bool(action.meta.get("chunk_final"))) if self.control == "eef" else {}
        if self.control == "joints":
            self.sim.step(data)
        self._t += 1
        observation = self._observe(None, extra)
        if self.video_every and self._t % self.video_every == 0:
            self.frames.append(observation.images["scene"])
        return StepResult(observation=observation, info=self._trace())

    def _step_eef(self, target: np.ndarray, final: bool) -> dict:
        """Follow the Cartesian target for one control step; a finished move is left to settle."""
        state, command = self.sim.state(), np.empty(14)
        for side in SIDES:
            command[ARM[side]] = self._trackers[side].solve(target[ARM[side]], state[ARM[side]])
            command[GRIP[side]] = target[GRIP[side]]
        for _ in range(1 + SETTLE_STEPS * final):
            self.sim.step(command)
        state = self.sim.state()
        report = eef.motion_report(self._trackers, {side: state[ARM[side]] for side in SIDES}, complete=final)
        if final:
            for tracker in self._trackers.values():
                tracker.window = eef.Window()
        return {"motion_report": report}

    def close(self) -> None:
        self.sim.close()

    def save_video(self, path) -> None:
        if self.frames:
            iio.imwrite(path, np.stack(self.frames), fps=round(1.0 / 0.034 / self.video_every))

    # -- observation ----------------------------------------------------------

    def _observe(self, instruction: str | None, extra: dict | None = None) -> Observation:
        sim, state = self.sim, self.sim.state()
        if self.control == "eef":
            pose = [self._trackers[side].observe(state[ARM[side]], state[GRIP[side]]) for side in SIDES]
            return Observation(
                images=_LazyImages({name: (lambda camera=camera: sim.render(camera)) for name, camera in EEF_CAMERAS.items()}),
                state={eef.EEF_STATE: np.concatenate(pose), "joint_pos": state},
                instruction=instruction,
                extra=extra or {},
            )
        wrist = _WRIST_CAMERA[sim.skills.held_side or "right"]
        images = _LazyImages(
            {
                "scene": lambda: policy_image(sim),
                "wrist": lambda: policy_image(sim, wrist),
                "top": lambda: policy_image(sim, "top"),
            }
        )
        return Observation(
            images=images,
            state={"joint_pos": state, "holding": np.array([float(sim.skills.is_holding(state))])},
            instruction=instruction,
        )

    # -- privileged trace for grading -----------------------------------------

    def _index_bodies(self) -> None:
        model, spec = self.sim.model, self.episode.spec
        names = {b: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)}
        self._finger_bodies = {}
        for body, name in names.items():
            for side in SIDES:
                for finger in ("lf", "rf"):
                    if name.startswith(f"{side}_{finger}_"):
                        self._finger_bodies[body] = (side, finger)
        self._item_bodies = {b: n[len("item_") :] for b, n in names.items() if n in {item_body(i.name) for i in spec.items}}
        self._person_bodies = {b: n[len("person_") :] for b, n in names.items() if n in {person_body(p.id) for p in spec.persons}}

    def _pad_centre(self, side: str) -> np.ndarray:
        site = self.sim.skills.kin[side].site
        return self.sim.data.site_xpos[site] + self.sim.data.site_xmat[site].reshape(3, 3) @ PAD_CENTRE

    def _site(self, name: str) -> list[float]:
        site = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return [round(float(v), 4) for v in self.sim.data.site_xpos[site]]

    def _item_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        body = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, item_body(name))
        return self.sim.data.xpos[body].copy(), self.sim.data.xmat[body].reshape(3, 3).copy()

    def _trace(self) -> dict:
        model, data = self.sim.model, self.sim.data
        fingers: dict[str, set] = {name: set() for name in self._item_bodies.values()}
        person_touch: dict[str, set] = {pid: set() for pid in self._person_bodies.values()}
        on_table: set[str] = set()
        for contact in data.contact[: data.ncon]:
            b1, b2 = int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])
            for a, b in ((b1, b2), (b2, b1)):
                if a in self._item_bodies:
                    if b in self._finger_bodies:
                        fingers[self._item_bodies[a]].add(self._finger_bodies[b])
                    elif b == 0:
                        on_table.add(self._item_bodies[a])
                if a in self._person_bodies and b != 0:
                    other = self._item_bodies.get(b) or ("robot" if b not in self._person_bodies else None)
                    if other:
                        person_touch[self._person_bodies[a]].add(other)
        items = {}
        for name in self._item_bodies.values():
            pos, rot = self._item_pose(name)
            grasped_by = next((s for s in SIDES if {(s, "lf"), (s, "rf")} <= fingers[name]), None)
            items[name] = {
                "sites": {which: self._site(site) for which, site in self._item_sites[name].items()},
                "pos": [round(float(v), 4) for v in pos],
                "x_axis": [round(float(v), 4) for v in rot[:, 0]],
                "up": round(float(rot[2, 2]), 4),
                "lift": round(float(pos[2] - self._rest_height[name]), 4),
                "grasped_by": grasped_by,
                "on_table": name in on_table,
            }
        return {
            "t": self._t,
            "items": items,
            "persons": self._person_sites,
            "grippers": {side: [round(float(v), 4) for v in self._pad_centre(side)] for side in SIDES},
            "gripper_cmd": dict(self._gripper_cmd),
            "person_contacts": {pid: sorted(touching) for pid, touching in person_touch.items()},
        }

    # -- skills offered to the policy -----------------------------------------

    def _run_skill(self, name: str, args: dict, plan) -> ToolResult:
        call = {"t": self._t, "name": name, "args": args, "ok": True, "error": None}
        self.skill_calls.append(call)
        self.sim.skills.sync(self.sim.data.qpos)
        try:
            desired = plan()
        except SkillError as exc:
            call.update(ok=False, error=str(exc))
            return ToolResult(error=str(exc))
        return ToolResult(chunk=ActionChunk(actions=[Action(data=a) for a in desired]), note="executed")

    def _pick(self, args: dict, observation: Observation) -> ToolResult:
        object_id, variant = args.get("object_id"), args.get("grasp_variant", 0)
        if not isinstance(object_id, str):
            return ToolResult(error="object_id must be a string such as '07'")
        if not isinstance(variant, int) or isinstance(variant, bool):
            return ToolResult(error="grasp_variant must be an integer")
        item = self.episode.spec.item_by_label(object_id)
        if item is None:
            return ToolResult(error=f"no object with id {object_id!r} in the scene")

        def plan():
            skills, state = self.sim.skills, observation.state["joint_pos"]
            if skills.held_side is not None and not skills.is_holding(state):
                # The last grasp came up empty or the object was lost; the gripper is free again.
                skills.release()
            pos, yaw = self.sim.item_pose(item.name)
            body = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, item_body(item.name))
            return skills.pick(state, pos, yaw, item.kind, variant, self.arm, body)

        return self._run_skill("pick", {"object_id": object_id, "grasp_variant": variant}, plan)

    def _rotate_held(self, args: dict, observation: Observation) -> ToolResult:
        delta = args.get("delta_yaw_deg")
        if not isinstance(delta, (int, float)) or isinstance(delta, bool) or not -180.0 <= delta <= 180.0:
            return ToolResult(error="delta_yaw_deg must be a number between -180 and 180")
        return self._run_skill(
            "rotate_held",
            {"delta_yaw_deg": float(delta)},
            lambda: self.sim.skills.rotate_held(observation.state["joint_pos"], float(delta)),
        )

    def _present(self, args: dict, observation: Observation) -> ToolResult:
        person_id = args.get("person_id")
        if not isinstance(person_id, str) or person_id not in {p.id for p in self.episode.spec.persons}:
            return ToolResult(error=f"no person with id {person_id!r} in the scene")

        def plan():
            site = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_SITE, person_site(person_id, "present"))
            return self.sim.skills.present(observation.state["joint_pos"], self.sim.data.site_xpos[site].copy())

        return self._run_skill("present", {"person_id": person_id}, plan)

    def contribute_tools(self, action_space: Box) -> ToolLibrary:
        if self.control == "eef":
            # A model moves the arms itself; the skills must not appear among its tools.
            return ToolLibrary([])
        return ToolLibrary(
            [
                Tool(
                    "pick",
                    _schema(
                        "pick",
                        "Approach, grasp and lift the object shown with this ID.",
                        {"object_id": {"type": "string"}, "grasp_variant": {"type": "integer"}},
                        ["object_id"],
                    ),
                    self._pick,
                ),
                Tool(
                    "rotate_held",
                    _schema(
                        "rotate_held",
                        "Rotate the held object about the table's vertical axis (counter-clockwise seen from above).",
                        {"delta_yaw_deg": {"type": "number"}},
                        ["delta_yaw_deg"],
                    ),
                    self._rotate_held,
                ),
                Tool(
                    "present",
                    _schema(
                        "present",
                        "Carry the held object to the point in front of this person's open hand, keeping its orientation.",
                        {"person_id": {"type": "string"}},
                        ["person_id"],
                    ),
                    self._present,
                ),
            ]
        )
