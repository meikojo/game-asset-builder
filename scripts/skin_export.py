#!/usr/bin/env python3
"""Code-only GLB skinning export (no Blender): skeleton + weights + GLB.

Builds the same character via build_character.build(), then:
  - lays out a humanoid bone hierarchy from the spec joints
    (root>pelvis>spine>chest>neck>head, clavicles, arms, legs),
  - assigns vertex weights: distance-to-bone-segment blend (top-4,
    normalized) for body/clothing parts, rigid single-bone weights for
    armor/gear/hair/weapon parts (rigid items must not stretch),
  - writes a skinned GLB with pygltflib (JOINTS_0/WEIGHTS_0 + IBMs).

Bind pose = the spec's pose (use a neutral/A-pose spec for animation).
Usage: python skin_export.py specs/hero_neutral.json [--out path.glb]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_character as bc
from build_character import categorize_part


def build_skeleton(spec):
    J = lambda k: np.array(spec["joints"][k], float)
    pelvis, chest, neck, head = J("pelvis"), J("chest"), J("neck"), J("head")
    hh = spec.get("extras", {}).get("head_height", 0.27)
    bones = []  # (name, parent_name, world_pos, segment_end)

    def add(name, parent, pos, end):
        bones.append((name, parent, np.array(pos, float), np.array(end, float)))

    add("root", None, [0, 0, 0], pelvis)
    add("pelvis", "root", pelvis, pelvis + (chest - pelvis) * 0.35)
    add("spine_01", "pelvis", pelvis + (chest - pelvis) * 0.35, pelvis + (chest - pelvis) * 0.65)
    add("spine_02", "spine_01", pelvis + (chest - pelvis) * 0.65, chest)
    add("chest", "spine_02", chest, neck)
    add("neck", "chest", neck, head)
    add("head", "neck", head, head + np.array([0, hh * 0.55, 0]))
    for suf, sh_k, el_k, wr_k in (("L", "shoulder_l", "elbow_l", "wrist_l"),
                                  ("R", "shoulder_r", "elbow_r", "wrist_r")):
        sh, el, wr = J(sh_k), J(el_k), J(wr_k)
        clav = chest + (sh - chest) * 0.45
        hand_end = wr + (wr - el) / max(1e-9, np.linalg.norm(wr - el)) * 0.17
        add(f"clavicle_{suf}", "chest", clav, sh)
        add(f"upper_arm_{suf}", f"clavicle_{suf}", sh, el)
        add(f"forearm_{suf}", f"upper_arm_{suf}", el, wr)
        add(f"hand_{suf}", f"forearm_{suf}", wr, hand_end)
    for suf, hip_k, knee_k, ank_k in (("L", "hip_l", "knee_l", "ankle_l"),
                                      ("R", "hip_r", "knee_r", "ankle_r")):
        hip, knee, ank = J(hip_k), J(knee_k), J(ank_k)
        toe = ank + np.array([0, -0.05, 0.20])
        add(f"thigh_{suf}", "pelvis", hip, knee)
        add(f"calf_{suf}", f"thigh_{suf}", knee, ank)
        add(f"foot_{suf}", f"calf_{suf}", ank, toe)
    return bones


def seg_distances(verts, a, b):
    ab = b - a
    t = np.clip(((verts - a) @ ab) / max(1e-12, float(ab @ ab)), 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(verts - proj, axis=1)


SKINNED_PREFIXES = ("Torso", "Neck", "Head", "Arm", "Leg", "Hand", "Delt", "ShoulderRing", "Trap", "Jaw", "Cheek")


def compute_weights(parts, bones):
    """Return per-part (joints uint8 Nx4, weights float32 Nx4)."""
    idx = {name: i for i, (name, _, _, _) in enumerate(bones)}
    segs = [(pos, end) for _, _, pos, end in bones]
    # rigid bone name overrides by category (from builder categorize)
    rigid_map = {"chest": "chest", "pelvis": "pelvis", "head": "head", "root": "root",
                 "hand_R": "hand_R", "hand_L": "hand_L", "spine_02": "spine_02"}
    out = []
    for mesh, mat, d in parts:
        verts = np.array(mesh.verts)
        name = mesh.name
        cat, bone, deform = categorize_part(name)
        is_skin = any(name.startswith(p) for p in SKINNED_PREFIXES) or "Thigh" in name or "Seam" in name
        # thigh/shin pants are clothing over body: skin them with distance weights too
        if name.startswith("Leg"):
            is_skin = True
        if is_skin and deform == "skinned":
            D = np.stack([seg_distances(verts, a, b) for a, b in segs], axis=1)  # N x B
            W = 1.0 / (D + 0.015) ** 2
            top = np.argsort(-W, axis=1)[:, :4]
            wtop = np.take_along_axis(W, top, axis=1)
            wtop = wtop / np.maximum(1e-12, wtop.sum(axis=1, keepdims=True))
            J = top.astype(np.uint8)
            Wout = wtop.astype(np.float32)
        else:
            bname = rigid_map.get(bone, bone)
            if bname not in idx:
                # thigh_L etc from categorize are valid; fallbacks:
                bname = {"thigh_L": "thigh_L", "thigh_R": "thigh_R", "calf_L": "calf_L", "calf_R": "calf_R",
                         "foot_L": "foot_L", "foot_R": "foot_R"}.get(bname, "root")
            J = np.zeros((len(verts), 4), np.uint8); J[:, 0] = idx.get(bname, 0)
            Wout = np.zeros((len(verts), 4), np.float32); Wout[:, 0] = 1.0
        out.append((J, Wout))
    return out


def export_skinned(spec, out_path):
    import pygltflib as gl
    from pygltflib import (GLTF2, Scene, Node, Mesh, Primitive, Material,
                           PbrMetallicRoughness, Skin, Buffer, BufferView, Accessor, Asset)

    parts = bc.build(spec)
    bones = build_skeleton(spec)
    weights = compute_weights(parts, bones)
    bidx = {name: i for i, (name, _, _, _) in enumerate(bones)}

    blob = bytearray()
    bufferviews, accessors = [], []

    def add_view(data_bytes, target):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(data_bytes)
        bufferviews.append(BufferView(buffer=0, byteOffset=off, byteLength=len(data_bytes), target=target))
        return len(bufferviews) - 1

    def add_accessor(arr, comp_type, type_str, target=34962, normalized=False):
        arr = np.asarray(arr)
        bv = add_view(arr.tobytes(), target)
        acc = Accessor(bufferView=bv, byteOffset=0, componentType=comp_type, count=int(arr.shape[0]),
                       type=type_str, min=arr.min(axis=0).astype(float).tolist() if arr.ndim > 1 else [float(arr.min())],
                       max=arr.max(axis=0).astype(float).tolist() if arr.ndim > 1 else [float(arr.max())])
        if normalized:
            acc.normalized = True
        accessors.append(acc)
        return len(accessors) - 1

    # materials (dedup by material slot name)
    mat_ids = {}
    materials = []
    for _, mat, d in parts:
        if mat in mat_ids:
            continue
        rgb = np.array(d["rgb"], float)
        rgba = (rgb / 255.0 if rgb.max() > 1.01 else rgb).tolist() + [1.0]
        kw = dict(baseColorFactor=rgba, metallicFactor=float(d.get("metallic", 0.0)),
                  roughnessFactor=float(d.get("roughness", 0.6)))
        m = Material(name=mat, pbrMetallicRoughness=PbrMetallicRoughness(**kw))
        if d.get("emissive"):
            e = np.array(d["emissive"], float)
            m.emissiveFactor = (e / 255.0 if e.max() > 1.01 else e).tolist()
        materials.append(m)
        mat_ids[mat] = len(materials) - 1

    meshes = []
    for (mesh, mat, d), (J, W) in zip(parts, weights):
        verts = np.array(mesh.verts, dtype=np.float32)
        tris = np.array(mesh.triangles(), dtype=np.uint32)
        pos_acc = add_accessor(verts, 5126, "VEC3")
        nor_acc = add_accessor(np.array(mesh.vertex_normals(), dtype=np.float32), 5126, "VEC3")
        uv_acc = add_accessor(np.array(mesh.uvs, dtype=np.float32), 5126, "VEC2")
        j_acc = add_accessor(J, 5121, "VEC4")
        w_acc = add_accessor(W, 5126, "VEC4")
        idx_acc = add_accessor(tris.ravel().astype(np.uint32), 5125, "SCALAR", target=34963)
        prim = Primitive(attributes={"POSITION": pos_acc, "NORMAL": nor_acc, "TEXCOORD_0": uv_acc,
                                     "JOINTS_0": j_acc, "WEIGHTS_0": w_acc},
                         indices=idx_acc, material=mat_ids[mat], mode=4)
        meshes.append(Mesh(name=mesh.name, primitives=[prim]))

    # inverse bind matrices (translation-only bind pose)
    ibms = []
    for _, _, pos, _ in bones:
        m = np.eye(4); m[:3, 3] = -pos
        ibms.append(m.T.ravel())  # column-major
    ibm_acc = add_accessor(np.array(ibms, dtype=np.float32), 5126, "MAT4", target=34962)

    # nodes: bones first (hierarchy), then mesh nodes
    nodes = []
    children_of = {i: [] for i in range(len(bones))}
    root_idx = None
    for i, (name, parent, pos, _) in enumerate(bones):
        if parent is None:
            local = pos.copy(); root_idx = i
        else:
            local = pos - bones[bidx[parent]][2]
            children_of[bidx[parent]].append(i)
        nodes.append(Node(name=name, translation=local.astype(float).tolist()))
    for i, nd in enumerate(nodes[:len(bones)]):
        if children_of[i]:
            nd.children = children_of[i]
    mesh_node_ids = []
    for mi, (mesh, _, _) in enumerate(parts):
        nodes.append(Node(name=mesh.name, mesh=mi, skin=0))
        mesh_node_ids.append(len(nodes) - 1)

    skin = Skin(name="Armature", joints=list(range(len(bones))),
                inverseBindMatrices=ibm_acc, skeleton=root_idx)
    scene_nodes = [root_idx] + mesh_node_ids
    g = GLTF2(asset=Asset(version="2.0", generator="game-asset-builder skin_export (no Blender)"))
    g.scenes = [Scene(name=spec.get("name", "character"), nodes=scene_nodes)]
    g.scene = 0
    g.nodes = nodes
    g.meshes = meshes
    g.materials = materials
    g.skins = [skin]
    g.accessors = accessors
    g.bufferViews = bufferviews
    g.buffers = [Buffer(byteLength=len(blob))]
    g.set_binary_blob(bytes(blob))
    g.save_binary(str(out_path))
    print(f"wrote skinned GLB: {out_path} ({len(meshes)} meshes, {len(bones)} bones)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else Path(args.spec).parent.parent / "output" / spec["name"] / f"{spec['name']}_Skinned.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    export_skinned(spec, out)


if __name__ == "__main__":
    main()
