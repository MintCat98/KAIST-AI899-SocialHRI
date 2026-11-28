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


def load_avatar(directory: str | Path | None = None) -> Avatar:
    directory = Path(directory or os.environ.get("HRI_AVATAR_DIR") or DEFAULT_AVATAR_DIR)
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
class SceneSpec:
    persons: tuple[Person, ...]
    items: tuple[Item, ...]
    camera: Camera
    # Offset of the presentation point from the palm centre, in the avatar frame.
    present_offset: tuple[float, float, float] = (0.06, 0.0, 0.12)
    metadata: dict = field(default_factory=dict)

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


_ITEM_BUILDERS = {"mug": _add_mug}


def build_scene_xml(spec: SceneSpec, avatar: Avatar | None = None) -> str:
    """Return MJCF for the spec; load it with cwd=MODELS_DIR (env.reload_from_xml does)."""
    avatar = avatar or load_avatar()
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
    for item in spec.items:
        _ITEM_BUILDERS[item.kind](world, item, templates[item.kind])

    right, up, _ = spec.camera.axes()
    ET.SubElement(
        world, "camera", name=POLICY_CAMERA, pos=_fmt(spec.camera.pos), xyaxes=_fmt([*right, *up]),
        fovy=str(spec.camera.fovy),
    )
    return ET.tostring(root, encoding="unicode")
