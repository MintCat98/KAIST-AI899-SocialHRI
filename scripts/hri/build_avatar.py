"""Build the default Social-HRI avatar (posed OBJ + texture + metadata) from the CC0 GLB.

    cd scripts/hri && npm install      # once, for the GLB decoder
    uv run python scripts/hri/build_avatar.py

Output goes to social_hri/assets/avatar/ (`--pose hands_up`: social_hri/assets/avatar_hands_up/). To use a hand-posed Blender export instead,
overwrite avatar.obj / avatar.png there and update avatar.json (see the README next to it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SOURCE_URL = "https://tevy.dev/models/casual-walker/v1/lod1.glb"
SOURCE_PAGE = "https://tevy.dev/models/casual-walker"
SOURCE_SHA256 = "ed578eebe688843f684391719158a08bf454665fd63f16df6b4745a57cffda9f"

_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

# glTF (x=left, y=up, z=forward) -> MuJoCo avatar frame (x=forward, y=left, z=up).
_TO_MJ = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class Glb:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        json_len = struct.unpack_from("<I", raw, 12)[0]
        self.doc = json.loads(raw[20 : 20 + json_len])
        self.bin = raw[20 + json_len + 8 :]

    def view(self, index: int) -> bytes:
        bv = self.doc["bufferViews"][index]
        start = bv.get("byteOffset", 0)
        return self.bin[start : start + bv["byteLength"]]

    def accessor(self, index: int) -> np.ndarray:
        acc = self.doc["accessors"][index]
        bv = self.doc["bufferViews"][acc["bufferView"]]
        dtype = np.dtype(_DTYPES[acc["componentType"]])
        ncomp = _NCOMP[acc["type"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride") or dtype.itemsize * ncomp
        data = np.ndarray((acc["count"], ncomp), dtype, self.bin, start, (stride, dtype.itemsize))
        return np.array(data)


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def rotation_between(a, b) -> np.ndarray:
    """Shortest-arc rotation taking direction a to direction b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def frame(primary, secondary) -> np.ndarray:
    x = unit(primary)
    y = unit(secondary - (secondary @ x) * x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


class Skeleton:
    def __init__(self, glb: Glb):
        doc = glb.doc
        self.nodes = doc["nodes"]
        self.parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}
        self.name_to_node = {n.get("name"): i for i, n in enumerate(self.nodes)}
        skin = doc["skins"][0]
        self.joints = skin["joints"]
        self.inverse_bind = glb.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        self.local = {}
        for i, n in enumerate(self.nodes):
            m = np.eye(4)
            m[:3, :3] = quat_to_mat(n.get("rotation", [0, 0, 0, 1])) * np.asarray(n.get("scale", [1, 1, 1]))
            m[:3, 3] = n.get("translation", [0, 0, 0])
            self.local[i] = m
        self.order = self._topological()

    def _topological(self) -> list[int]:
        roots = [i for i in range(len(self.nodes)) if i not in self.parent]
        order, stack = [], roots[::-1]
        while stack:
            i = stack.pop()
            order.append(i)
            stack.extend(self.nodes[i].get("children", [])[::-1])
        return order

    def world(self) -> dict[int, np.ndarray]:
        out = {}
        for i in self.order:
            p = self.parent.get(i)
            out[i] = self.local[i] if p is None else out[p] @ self.local[i]
        return out

    def pos(self, name: str) -> np.ndarray:
        return self.world()[self.name_to_node[name]][:3, 3]

    def rotate_world(self, name: str, rot: np.ndarray) -> None:
        """Apply a world-frame rotation to a joint about its own origin."""
        i = self.name_to_node[name]
        p = self.parent.get(i)
        parent_rot = np.eye(3) if p is None else self.world()[p][:3, :3]
        # parent_rot may carry scale, so invert rather than transpose.
        self.local[i][:3, :3] = np.linalg.inv(parent_rot) @ rot @ parent_rot @ self.local[i][:3, :3]

    def skin_matrices(self) -> np.ndarray:
        world = self.world()
        return np.stack([world[j] @ self.inverse_bind[k] for k, j in enumerate(self.joints)])


def aim_bone(skel: Skeleton, joint: str, child: str, direction) -> None:
    skel.rotate_world(joint, rotation_between(skel.pos(child) - skel.pos(joint), direction))


def reach(skel: Skeleton, side: str, wrist_target) -> None:
    """Two-bone IK for one arm, elbow kept low and outward."""
    shoulder, elbow, wrist = (skel.pos(f"{n}_{side}") for n in ("upperarm", "forearm", "hand"))
    l1, l2 = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
    to_target = np.asarray(wrist_target, dtype=float) - shoulder
    dist = min(np.linalg.norm(to_target), 0.98 * (l1 + l2))
    axis = unit(to_target)
    along = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    radius = np.sqrt(max(l1 * l1 - along * along, 0.0))
    outward = np.array([1.0 if side == "L" else -1.0, 0.0, 0.0])
    bend = np.array([0.0, -1.0, 0.0]) + 0.4 * outward
    bend = unit(bend - (bend @ axis) * axis)
    new_elbow = shoulder + along * axis + radius * bend
    aim_bone(skel, f"upperarm_{side}", f"forearm_{side}", new_elbow - shoulder)
    aim_bone(skel, f"forearm_{side}", f"hand_{side}", shoulder + dist * axis - new_elbow)


def orient_hand(skel: Skeleton, side: str, fingers, thumb) -> None:
    hand = skel.pos(f"hand_{side}")
    rest = frame(skel.pos(f"middle_01_{side}") - hand, skel.pos(f"thumb_01_{side}") - hand)
    skel.rotate_world(f"hand_{side}", frame(np.asarray(fingers, float), np.asarray(thumb, float)) @ rest.T)


def rot_x(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def apply_receive_pose(skel: Skeleton) -> None:
    """Leaning over the table, right hand offered palm-up near the midline, left arm relaxed."""
    skel.rotate_world("spine", rot_x(26.0))
    skel.rotate_world("neck", rot_x(-16.0))
    reach(skel, "R", [-0.05, 0.90, 0.56])
    orient_hand(skel, "R", fingers=[0.0, -0.05, 1.0], thumb=[-1.0, 0.25, 0.0])
    aim_bone(skel, "upperarm_L", "forearm_L", [0.12, -1.0, 0.0])
    aim_bone(skel, "forearm_L", "hand_L", [0.08, -1.0, 0.10])


def apply_hands_up_pose(skel: Skeleton) -> None:
    """Both hands raised beside the shoulders, palms forward; left and right mirror each other.

    Elbows stay low so the hands end below the top of the head and inside the policy cameras' frames.
    """
    skel.rotate_world("spine", rot_x(8.0))
    for side, sign in (("L", 1.0), ("R", -1.0)):
        aim_bone(skel, f"upperarm_{side}", f"forearm_{side}", [0.55 * sign, -0.75, 0.25])
        aim_bone(skel, f"forearm_{side}", f"hand_{side}", [0.25 * sign, 0.85, 0.40])
        orient_hand(skel, side, fingers=[0.0, 1.0, 0.10], thumb=[-sign, 0.0, 0.0])


POSES = {"receive": apply_receive_pose, "hands_up": apply_hands_up_pose, "rest": lambda skel: None}
# The default avatar offers a hand; other poses are separate assets next to it.
POSE_FOLDERS = {"receive": "avatar", "rest": "avatar", "hands_up": "avatar_hands_up"}


def skin_mesh(glb: Glb, skel: Skeleton):
    prim = glb.doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pos = glb.accessor(attrs["POSITION"]).astype(float)
    nrm = glb.accessor(attrs["NORMAL"]).astype(float)
    uv = glb.accessor(attrs["TEXCOORD_0"]).astype(float)
    joints = glb.accessor(attrs["JOINTS_0"]).astype(int)
    weights = glb.accessor(attrs["WEIGHTS_0"]).astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    faces = glb.accessor(prim["indices"]).reshape(-1, 3).astype(int)
    blended = np.einsum("vk,vkij->vij", weights, skel.skin_matrices()[joints])
    out_pos = np.einsum("vij,vj->vi", blended[:, :3, :3], pos) + blended[:, :3, 3]
    out_nrm = np.einsum("vij,vj->vi", blended[:, :3, :3], nrm)
    out_nrm /= np.linalg.norm(out_nrm, axis=1, keepdims=True) + 1e-12
    return out_pos @ _TO_MJ.T, out_nrm @ _TO_MJ.T, uv, faces


def write_obj(path: Path, pos, nrm, uv, faces) -> None:
    lines = ["# Social-HRI avatar: x=forward, y=left, z=up, metres, origin on the ground between the feet"]
    lines += [f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for p in pos]
    lines += [f"vt {t[0]:.5f} {1.0 - t[1]:.5f}" for t in uv]
    lines += [f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}" for n in nrm]
    lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in faces + 1]
    path.write_text("\n".join(lines) + "\n")


def base_color_png(glb: Glb) -> bytes:
    doc = glb.doc
    tex = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    return glb.view(doc["images"][doc["textures"][tex]["source"]]["bufferView"])


def capsule(a, b, radius: float) -> dict:
    return {"type": "capsule", "fromto": [round(float(v), 4) for v in (*a, *b)], "size": radius}


def describe(skel: Skeleton, pos: np.ndarray, pose: str) -> dict:
    def mj(name: str) -> np.ndarray:
        return _TO_MJ @ skel.pos(name)

    hand, middle, index, pinky = (mj(f"{n}_R") for n in ("hand", "middle_01", "index_01", "pinky_01"))
    palm = (hand + middle + index + pinky) / 4.0
    normal = unit(np.cross(index - hand, pinky - hand))
    if pose == "receive" and normal[2] < 0:
        normal = -normal
    chest = mj("chest")
    front_x = float(pos[np.abs(pos[:, 2] - chest[2]) < 0.03, 0].max())
    return {
        "axes": {"forward": [1, 0, 0], "left": [0, 1, 0], "up": [0, 0, 1]},
        "height_m": round(float(pos[:, 2].max()), 4),
        "pose": pose,
        "receiving_hand": "right" if pose == "receive" else None,
        "palm_center": [round(float(v), 4) for v in palm],
        "palm_normal": [round(float(v), 4) for v in normal],
        "chest_label": [round(front_x + 0.004, 4), 0.0, round(float(chest[2]), 4)],
        "head": [round(float(v), 4) for v in mj("head")],
        "collision": [
            capsule(mj("hips") + [0, 0, 0.02], mj("neck"), 0.15),
            capsule(mj("thigh_L"), mj("foot_L") + [0, 0, 0.08], 0.08),
            capsule(mj("thigh_R"), mj("foot_R") + [0, 0, 0.08], 0.08),
            {"type": "sphere", "pos": [round(float(v), 4) for v in mj("head") + [0, 0, 0.08]], "size": 0.11},
            capsule(mj("upperarm_R"), mj("forearm_R"), 0.05),
            capsule(mj("forearm_R"), hand, 0.04),
            capsule(hand, 2 * middle - hand, 0.03),
            capsule(mj("upperarm_L"), mj("forearm_L"), 0.05),
            capsule(mj("forearm_L"), mj("hand_L"), 0.04),
            *([capsule(mj("hand_L"), 2 * mj("middle_01_L") - mj("hand_L"), 0.03)] if pose == "hands_up" else []),
        ],
    }


def fetch_source(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    src = cache / "casual-walker-v1-lod1.glb"
    if not src.exists():
        urllib.request.urlretrieve(SOURCE_URL, src)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(f"unexpected sha256 for {src}: {digest}")
    return src


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose", choices=tuple(POSES), default="receive")
    parser.add_argument("--source", type=Path, help="local copy of the source GLB (skips the download)")
    parser.add_argument("--cache", type=Path, default=REPO / "cache" / "hri")
    parser.add_argument("--out", type=Path, help="default: social_hri/assets/avatar, or avatar_<pose> for other poses")
    args = parser.parse_args()
    args.out = args.out or REPO / "social_hri" / "assets" / POSE_FOLDERS[args.pose]

    src = args.source or fetch_source(args.cache)
    args.cache.mkdir(parents=True, exist_ok=True)
    plain = args.cache / "avatar_plain.glb"
    subprocess.run(["node", str(Path(__file__).with_name("decode_glb.mjs")), str(src), str(plain)], check=True)

    glb = Glb(plain)
    skel = Skeleton(glb)
    POSES[args.pose](skel)
    pos, nrm, uv, faces = skin_mesh(glb, skel)

    args.out.mkdir(parents=True, exist_ok=True)
    write_obj(args.out / "avatar.obj", pos, nrm, uv, faces)
    (args.out / "avatar.png").write_bytes(base_color_png(glb))
    meta = {
        "name": "casual-walker",
        "mesh": "avatar.obj",
        "texture": "avatar.png",
        "source": {
            "page": SOURCE_PAGE,
            "url": SOURCE_URL,
            "version": "v1 LOD1",
            "license": "CC0 1.0",
            "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "conversion": "scripts/hri/build_avatar.py: meshopt/KTX2 decode, linear-blend-skinned "
            f"'{args.pose}' pose baked into vertices, axes remapped to x=forward y=left z=up",
        },
        **describe(skel, pos, args.pose),
    }
    (args.out / "avatar.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} ({len(pos)} vertices, {len(faces)} triangles, pose={args.pose})")


if __name__ == "__main__":
    main()
