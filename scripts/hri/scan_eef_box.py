"""Range the scripted solutions cover in end-effector coordinates.

    uv run python scripts/hri/scan_eef_box.py --layouts 6

Plans pick -> rotate -> present for every episode (no physics) and prints, per arm, the span
of each eef dimension over all waypoints and over the poses a skill ends in (lifted, turned,
presented). The action box in `social_hri/eef.py` (EEF_LOW / EEF_HIGH) must contain them; rerun
this after moving the home pose, the recipients or the item ranges.
"""

from __future__ import annotations

import argparse
from functools import partial

import mujoco
import numpy as np

from social_hri.eef import EEF_PARTS, ArmTracker
from social_hri.ik import SIDES
from social_hri.scene import item_body, person_site
from social_hri.sim import HriSim
from social_hri.skills import ARM, SkillError
from social_hri.tasks import (
    T1,
    T2,
    T3,
    t1_episodes,
    t2_episodes,
    t3_episodes,
    t4_episodes,
    to_task,
)

GENERATORS = {
    "t1": t1_episodes,
    "t2": partial(t2_episodes, condition="explicit"),
    "t3": partial(t3_episodes, condition="implicit"),
    "t4": partial(t4_episodes, condition="attribute"),
}


def steps(scene) -> tuple[str, float, str | None]:
    spec, kind = scene.target.spec, scene.target.kind
    if kind == T1:
        return spec["target_item"], 0.0, None
    if kind == T2:
        return spec["item"], 0.0, spec["elder"]
    if kind == T3:
        return spec["item"], spec["required_yaw_deg"], spec["person"]
    item = next(name for name, item_kind in spec["kinds"].items() if item_kind == spec["expected"])
    return item, 0.0, spec["person"]


def plan_steps(sim: HriSim, episode, item: str, turn: float, person: str | None) -> list:
    """The skill calls of the scripted solution, each planned from the state it meets."""
    skills = sim.skills
    pos, yaw = sim.item_pose(item)
    body = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, item_body(item))
    plans = [lambda: skills.pick(sim.state(), pos, yaw, episode.spec.item(item).kind, body=body)]
    if abs(turn) > 5.0:
        plans.append(lambda: skills.rotate_held(sim.state(), turn))
    if person is not None:
        site = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, person_site(person, "present"))
        plans.append(lambda: skills.present(sim.state(), sim.data.site_xpos[site].copy()))
    return plans


def scan(sim: HriSim, layouts: int, seed: int = 0, tasks=tuple(GENERATORS)) -> tuple[dict, dict]:
    """Eef poses (6-D, per arm) the scripted solutions pass through, and those they end a skill in."""
    every = {side: [] for side in SIDES}
    key = {side: [] for side in SIDES}
    for name in tasks:
        episodes = GENERATORS[name](sim, layouts, seed)
        for episode, scene in zip(episodes, to_task(name, episodes).scenes, strict=True):
            sim.load(episode.spec, seed=0)
            skills = sim.skills
            trackers = {side: ArmTracker(skills.kin[side]) for side in SIDES}
            for side in SIDES:
                trackers[side].reset(skills.home[ARM[side]])
            for plan in plan_steps(sim, episode, *steps(scene)):
                skills.sync(sim.data.qpos)
                try:
                    actions = plan()
                except SkillError as exc:
                    print(f"{episode.id}: {exc}")
                    break
                side = skills.held_side
                for action in actions:
                    sim.step(action)
                    every[side].append(trackers[side].observe(sim.state()[ARM[side]], 0.0)[:6])
                key[side].append(every[side][-1])
    return every, key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layouts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sim = HriSim()
    every, key = scan(sim, args.layouts, args.seed)
    sim.close()

    np.set_printoptions(precision=3, suppress=True)
    for label, rows in (("all waypoints", every), ("poses a skill ends in", key)):
        print(f"\n{label}")
        for side in SIDES:
            values = np.array(rows[side])
            if not len(values):
                continue
            print(f"  {side} ({len(values)})")
            for i, part in enumerate(EEF_PARTS[:6]):
                print(f"    {part:<6} {values[:, i].min():7.3f} .. {values[:, i].max():7.3f}")


if __name__ == "__main__":
    main()
