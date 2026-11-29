"""Scene description and MJCF generation for the Social-HRI tasks.

The scene is derived at runtime from the ABC mug-flip scene (robot, table, cameras, mug
physics); the original XML is left untouched.
"""

from __future__ import annotations

import copy
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import abc_sim

MODELS_DIR = Path(abc_sim.__file__).parent / "models"
BASE_SCENE_XML = MODELS_DIR / "yam_mug_flip_scene.xml"
DEFAULT_AVATAR_DIR = Path(__file__).parent / "assets" / "avatar"
# Asset folder and override variable per avatar pose. "receive" offers one hand over the table;
# "hands_up" holds both hands up symmetrically, so neither hand is nearer to an item.
AVATAR_POSES = {
    "receive": (DEFAULT_AVATAR_DIR, "HRI_AVATAR_DIR"),
    "hands_up": (DEFAULT_AVATAR_DIR.with_name("avatar_hands_up"), "HRI_AVATAR_HANDS_UP_DIR"),
}

TABLE_Z = 0.75
TABLE_X = (0.3025, 0.8975)
TABLE_Y = (-0.65, 0.65)
# Sites and markers the policy camera must not see.
HIDDEN_GROUP = 4
LABEL_TEXTURE_SIZE = 128
POLICY_CAMERA = "hri"

_BASE_OBJECT_BODIES = ("tray", "mug_1", "mug_2", "mug_3", "mug_4")
_WALL_GEOMS = ("back_wall", "left_wall", "right_wall")
_MUG_TEMPLATE_BODY = "mug_1"
_MUG_REST_HEIGHT = 0.05


@dataclass(frozen=True)
class Avatar:
    directory: Path
    meta: dict

    def point(self, key: str) -> np.ndarray:
        return np.asarray(self.meta[key], dtype=float)


def load_avatar(directory: str | Path | None = None, pose: str = "receive") -> Avatar:
    default, variable = AVATAR_POSES[pose]
    directory = Path(directory or os.environ.get(variable) or default)
    return Avatar(directory, json.loads((directory / "avatar.json").read_text()))


@dataclass(frozen=True)
class Person:
    id: str
    xy: tuple[float, float]
    yaw: float
    show_label: bool = False

    @property
    def forward(self) -> np.ndarray:
        return np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])

    @property
    def left(self) -> np.ndarray:
        return np.array([-math.sin(self.yaw), math.cos(self.yaw), 0.0])

    def to_world(self, local) -> np.ndarray:
        local = np.asarray(local, dtype=float)
        return np.array([*self.xy, 0.0]) + local[0] * self.forward + local[1] * self.left + [0, 0, local[2]]


@dataclass(frozen=True)
class Item:
    name: str
    kind: str
    xy: tuple[float, float]
    yaw: float = 0.0
    # Neutral number drawn next to the item in the policy image.
    label: str = ""


@dataclass(frozen=True)
class Camera:
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    fovy: float = 50.0

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        forward = np.subtract(self.lookat, self.pos)
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right = right / np.linalg.norm(right)
        return right, np.cross(right, forward), forward


@dataclass(frozen=True)
class Prop:
    """Fixed scenery the robot does not handle, e.g. a dish in front of a person."""

    kind: str
    xy: tuple[float, float]


@dataclass(frozen=True)
class SceneSpec:
    persons: tuple[Person, ...]
    items: tuple[Item, ...]
    camera: Camera
    # Offset of the presentation point from the palm centre, in the avatar frame.
    present_offset: tuple[float, float, float] = (0.0, 0.0, 0.11)
    metadata: dict = field(default_factory=dict)
    props: tuple[Prop, ...] = ()
    # Avatar pose of every person in the scene; a key of AVATAR_POSES.
    pose: str = "receive"

    def person(self, person_id: str) -> Person:
        return next(p for p in self.persons if p.id == person_id)

    def item(self, name: str) -> Item:
        return next(i for i in self.items if i.name == name)

    def item_by_label(self, label: str) -> Item | None:
        return next((i for i in self.items if i.label == label), None)


def item_body(name: str) -> str:
    return f"item_{name}"


def item_joint(name: str) -> str:
    return f"item_{name}_jnt"


def item_site(name: str, which: str) -> str:
    return f"item_{name}_{which}"


def person_body(person_id: str) -> str:
    return f"person_{person_id}"


def person_site(person_id: str, which: str) -> str:
    return f"person_{person_id}_{which}"


def label_texture(person_id: str) -> str:
    return f"person_{person_id}_label"


def _fmt(values) -> str:
    return " ".join(f"{float(v):.5g}" for v in values)


def _yaw_quat(yaw: float) -> str:
    return _fmt([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _remove_named(parent: ET.Element, tag: str, names) -> None:
    for child in list(parent):
        if child.tag == tag and child.get("name") in names:
            parent.remove(child)


def _add_avatar_assets(asset: ET.Element, avatar: Avatar) -> None:
    meta = avatar.meta
    ET.SubElement(asset, "mesh", name="avatar", file=str(avatar.directory / meta["mesh"]))
    if meta.get("texture"):
        ET.SubElement(asset, "texture", name="avatar", type="2d", file=str(avatar.directory / meta["texture"]))
        ET.SubElement(asset, "material", name="avatar", texture="avatar", specular="0.05", shininess="0.05")
    else:
        ET.SubElement(asset, "material", name="avatar", rgba=_fmt(meta.get("rgba", [0.6, 0.6, 0.65, 1.0])))


def _add_person(world: ET.Element, asset: ET.Element, person: Person, avatar: Avatar, spec: SceneSpec) -> None:
    body = ET.SubElement(
        world, "body", name=person_body(person.id), pos=_fmt([*person.xy, 0.0]), quat=_yaw_quat(person.yaw)
    )
    ET.SubElement(
        body, "geom", type="mesh", mesh="avatar", material="avatar", contype="0", conaffinity="0", group="2",
        density="0",
    )
    for shape in avatar.meta["collision"]:
        attrs = {"type": shape["type"], "size": str(shape["size"]), "group": "3", "rgba": "0 0 0 0"}
        attrs.update(fromto=_fmt(shape["fromto"])) if shape["type"] == "capsule" else attrs.update(pos=_fmt(shape["pos"]))
        ET.SubElement(body, "geom", attrs)

    palm = avatar.point("palm_center")
    for which, pos in (("palm", palm), ("present", palm + spec.present_offset), ("head", avatar.point("head"))):
        ET.SubElement(
            body, "site", name=person_site(person.id, which), pos=_fmt(pos), size="0.01", group=str(HIDDEN_GROUP)
        )

    head = avatar.point("head") + [0.12, 0.0, 0.06]
    ET.SubElement(
        body, "camera", name=person_site(person.id, "view"), pos=_fmt(head),
        xyaxes=_fmt([0, -1, 0, 0.5, 0, 0.866]), fovy="75",
    )

    if person.show_label:
        size = str(LABEL_TEXTURE_SIZE)
        ET.SubElement(
            asset, "texture", name=label_texture(person.id), type="2d", builtin="flat", rgb1="1 1 1",
            width=size, height=size,
        )
        ET.SubElement(asset, "material", name=label_texture(person.id), texture=label_texture(person.id))
        # Thin plate whose local z points along the avatar's forward axis.
        ET.SubElement(
            body, "geom", name=label_texture(person.id), type="box", size="0.07 0.07 0.002",
            pos=_fmt(avatar.point("chest_label")), quat=_fmt([0.5, 0.5, 0.5, 0.5]),
            material=label_texture(person.id), contype="0", conaffinity="0", group="2", density="0",
        )


def _add_mug(world: ET.Element, item: Item, template: ET.Element) -> None:
    body = ET.SubElement(
        world, "body", name=item_body(item.name),
        pos=_fmt([*item.xy, TABLE_Z + _MUG_REST_HEIGHT]), quat=_yaw_quat(item.yaw),
    )
    ET.SubElement(body, "freejoint", name=item_joint(item.name))
    for geom in template.findall("geom"):
        geom = copy.deepcopy(geom)
        if geom.get("material", "").endswith("_color"):
            geom.set("material", "mug_1_color")
        body.append(geom)
    ET.SubElement(body, "site", name=item_body(item.name), pos="0 0 0", size="0.005", group=str(HIDDEN_GROUP))


@dataclass(frozen=True)
class RestingKind:
    """A thin object lying on a holder block so that a gripper can close around the free end.

    Item frame: x is the long axis with the handle at -x, z is up, origin at the centre.
    Collision is a few boxes (centre, half size, mass); the scanned mesh is visual only.
    """

    boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float], float], ...]
    holder_x: float
    holder_half: tuple[float, float]
    sites: dict[str, tuple[float, float, float]]
    mesh: str | None = None
    rods: tuple[tuple[float, float, float], ...] = ()


HOLDER_HEIGHT = 0.05
_HALF_THICKNESS = 0.007
YCB_DIR = MODELS_DIR / "assets" / "hri_ycb"
RESTING_KINDS = {
    "scissors": RestingKind(
        boxes=(((-0.06, 0.0, 0.0), (0.04, 0.042, _HALF_THICKNESS), 0.05), ((0.05, 0.003, 0.0), (0.05, 0.009, _HALF_THICKNESS), 0.015)),
        holder_x=-0.05,
        holder_half=(0.04, 0.045),
        sites={"handle": (-0.06, 0.0, 0.0), "tip": (0.10, 0.0, 0.0)},
        mesh="scissors",
    ),
    "fork": RestingKind(
        boxes=(((0.06, 0.0, 0.0), (0.04, 0.013, _HALF_THICKNESS), 0.03), ((-0.04, 0.0, 0.0), (0.06, 0.009, _HALF_THICKNESS), 0.015)),
        holder_x=0.045,
        holder_half=(0.04, 0.03),
        sites={"handle": (-0.06, 0.0, 0.0), "tip": (0.10, 0.0, 0.0)},
        mesh="fork",
    ),
    # One rigid pair: two rods side by side, handled as a single utensil.
    "chopsticks": RestingKind(
        boxes=(((0.06, 0.0, 0.0), (0.05, 0.011, _HALF_THICKNESS), 0.03), ((-0.05, 0.0, 0.0), (0.06, 0.011, _HALF_THICKNESS), 0.012)),
        holder_x=0.05,
        holder_half=(0.04, 0.03),
        sites={"handle": (-0.06, 0.0, 0.0), "tip": (0.11, 0.0, 0.0)},
        rods=((0.11, 0.007, 0.004), (0.11, -0.007, 0.004)),
    ),
}


def missing_assets(kinds) -> list[Path]:
    """Scanned meshes the given item kinds need but that are not on disk yet."""
    needed = {RESTING_KINDS[k].mesh for k in kinds if k in RESTING_KINDS and RESTING_KINDS[k].mesh}
    return [YCB_DIR / name / "textured.obj" for name in sorted(needed) if not (YCB_DIR / name / "textured.obj").exists()]


def _add_resting(world: ET.Element, asset: ET.Element, item: Item) -> None:
    kind = RESTING_KINDS[item.kind]
    cos, sin = math.cos(item.yaw), math.sin(item.yaw)
    holder_xy = (item.xy[0] + cos * kind.holder_x, item.xy[1] + sin * kind.holder_x)
    ET.SubElement(
        world, "geom", name=f"{item_body(item.name)}_holder", type="box",
        size=_fmt([*kind.holder_half, HOLDER_HEIGHT / 2]), pos=_fmt([*holder_xy, TABLE_Z + HOLDER_HEIGHT / 2]),
        quat=_yaw_quat(item.yaw), rgba="0.25 0.25 0.28 1", friction="1.5 0.05 0.001",
    )
    body = ET.SubElement(
        world, "body", name=item_body(item.name),
        pos=_fmt([*item.xy, TABLE_Z + HOLDER_HEIGHT + _HALF_THICKNESS + 0.001]), quat=_yaw_quat(item.yaw),
    )
    ET.SubElement(body, "freejoint", name=item_joint(item.name))
    if kind.mesh:
        if asset.find(f"mesh[@name='{kind.mesh}']") is None:
            folder = YCB_DIR / kind.mesh
            ET.SubElement(asset, "mesh", name=kind.mesh, file=str(folder / "textured.obj"))
            ET.SubElement(asset, "texture", name=kind.mesh, type="2d", file=str(folder / "texture_map.png"))
            ET.SubElement(asset, "material", name=kind.mesh, texture=kind.mesh, specular="0.3", shininess="0.3")
        ET.SubElement(
            body, "geom", type="mesh", mesh=kind.mesh, material=kind.mesh, contype="0", conaffinity="0", group="2",
            density="0",
        )
    for length, y, radius in kind.rods:
        ET.SubElement(
            body, "geom", type="capsule", fromto=_fmt([-length, y, 0, length, y, 0]), size=str(radius),
            rgba="0.55 0.36 0.2 1", contype="0", conaffinity="0", group="2", density="0",
        )
    for centre, half, mass in kind.boxes:
        ET.SubElement(
            body, "geom", type="box", pos=_fmt(centre), size=_fmt(half), mass=str(mass), group="3", rgba="0 0 0 0",
            condim="6", friction="3.0 0.03 0.003", priority="1", solref="0.004 1", solimp="0.998 0.998 0.001",
        )
    ET.SubElement(body, "site", name=item_body(item.name), pos="0 0 0", size="0.005", group=str(HIDDEN_GROUP))
    for name, pos in kind.sites.items():
        ET.SubElement(body, "site", name=item_site(item.name, name), pos=_fmt(pos), size="0.005", group=str(HIDDEN_GROUP))


_WHITE, _RICE = "0.96 0.96 0.95 1", "0.98 0.98 0.94 1"
# Dishes built from primitives: (geom type, position above the table, size, rgba).
FOODS = {
    # A dark bowl heaped with white rice.
    "rice": {
        "footprint": (0.072, 0.04),
        "geoms": (
            ("cylinder", (0.0, 0.0, 0.026), (0.072, 0.026), "0.10 0.14 0.32 1"),
            ("cylinder", (0.0, 0.0, 0.053), (0.064, 0.002), _RICE),
            ("ellipsoid", (0.0, 0.0, 0.055), (0.060, 0.060, 0.024), _RICE),
        ),
    },
    # A white plate with a steak, broccoli and carrots.
    "steak": {
        "footprint": (0.11, 0.02),
        "geoms": (
            ("cylinder", (0.0, 0.0, 0.005), (0.11, 0.005), _WHITE),
            ("ellipsoid", (-0.02, -0.01, 0.022), (0.055, 0.036, 0.013), "0.40 0.20 0.11 1"),
            ("box", (-0.02, -0.01, 0.034), (0.030, 0.003, 0.002), "0.20 0.09 0.05 1"),
            ("box", (-0.02, 0.005, 0.034), (0.026, 0.003, 0.002), "0.20 0.09 0.05 1"),
            ("sphere", (0.055, 0.035, 0.024), (0.016,), "0.16 0.46 0.18 1"),
            ("sphere", (0.070, 0.010, 0.024), (0.015,), "0.18 0.50 0.20 1"),
            ("sphere", (0.045, 0.058, 0.022), (0.013,), "0.16 0.46 0.18 1"),
            ("capsule", (0.045, -0.045, 0.018), (0.008, 0.022), "0.93 0.48 0.10 1"),
            ("capsule", (0.065, -0.030, 0.018), (0.008, 0.020), "0.93 0.48 0.10 1"),
        ),
    },
}


def _add_prop(world: ET.Element, index: int, prop: Prop) -> None:
    # The body name is neutral so nothing downstream can read the dish from it.
    body = ET.SubElement(world, "body", name=f"prop_{index}", pos=_fmt([*prop.xy, TABLE_Z]))
    food = FOODS[prop.kind]
    for kind, pos, size, rgba in food["geoms"]:
        attrs = {"type": kind, "pos": _fmt(pos), "size": _fmt(size), "rgba": rgba}
        if kind == "capsule":
            attrs["euler"] = "0 1.5708 0.6"
        ET.SubElement(body, "geom", attrs, contype="0", conaffinity="0", group="2")
    radius, half_height = food["footprint"]
    ET.SubElement(
        body, "geom", type="cylinder", pos=_fmt([0, 0, half_height]), size=_fmt([radius, half_height]),
        group="3", rgba="0 0 0 0",
    )


def build_scene_xml(spec: SceneSpec, avatar: Avatar | None = None) -> str:
    """Return MJCF for the spec; load it with cwd=MODELS_DIR (env.reload_from_xml does)."""
    avatar = avatar or load_avatar(pose=spec.pose)
    missing = missing_assets(item.kind for item in spec.items)
    if missing:
        raise FileNotFoundError(f"{missing[0]} not found: run `uv run python scripts/hri/prepare_ycb.py`")
    root = ET.parse(BASE_SCENE_XML).getroot()
    root.set("model", "yam_social_hri")
    world, asset = root.find("worldbody"), root.find("asset")

    templates = {"mug": copy.deepcopy(next(b for b in world.findall("body") if b.get("name") == _MUG_TEMPLATE_BODY))}
    _remove_named(world, "body", _BASE_OBJECT_BODIES)
    _remove_named(world, "geom", {f"{w}{s}" for w in _WALL_GEOMS for s in ("", "_collision")})
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)
    for child in list(asset):
        if child.get("name", "").startswith("tray_"):
            asset.remove(child)

    for direction in ("1 0 -0.5", "-1 0 -0.5"):
        ET.SubElement(
            world, "light", pos="0.6 0 2.4", dir=direction, directional="true", diffuse="0.15 0.15 0.15",
            specular="0 0 0", castshadow="false",
        )
    _add_avatar_assets(asset, avatar)
    for person in spec.persons:
        _add_person(world, asset, person, avatar, spec)
    for index, prop in enumerate(spec.props):
        _add_prop(world, index, prop)
    for item in spec.items:
        if item.kind in RESTING_KINDS:
            _add_resting(world, asset, item)
        else:
            _add_mug(world, item, templates[item.kind])

    right, up, _ = spec.camera.axes()
    ET.SubElement(
        world, "camera", name=POLICY_CAMERA, pos=_fmt(spec.camera.pos), xyaxes=_fmt([*right, *up]),
        fovy=str(spec.camera.fovy),
    )
    return ET.tostring(root, encoding="unicode")
