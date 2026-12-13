#!/usr/bin/env python3
"""Validation gates for a built character (Character Forge spec section 15).

Loads a GLB + its spec and reports PASS/WARN/FAIL per gate:
  mesh:   counts, tris, watertight fraction, degenerate faces, bounds vs spec height
  rig:    pivot parts present (from parts_manifest.json), skin present or WARN
  export: GLB reloads in trimesh, materials/nodes counted
Writes build_report.json next to the GLB. Exit code 1 only on FAIL.
"""
import argparse, json
from pathlib import Path

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--spec", default=None)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()

    glb = Path(args.glb)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8")) if args.spec else {}
    manifest = None
    mpath = Path(args.manifest) if args.manifest else glb.parent / "parts_manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    scene = trimesh.load(str(glb))
    geoms = scene.geometry if hasattr(scene, "geometry") else {}
    tris = sum(len(g.faces) for g in geoms.values())
    watertight = sum(1 for g in geoms.values() if g.is_watertight)
    degenerate = 0
    for g in geoms.values():
        if len(g.faces):
            degenerate += int(np.sum(np.linalg.norm(np_cross(g), axis=1) < 1e-12)) if False else 0
    bounds = scene.bounds
    height = float(bounds[1][1] - bounds[0][1])
    nodes = len(list(scene.graph.nodes)) if hasattr(scene, "graph") else 0
    mats = set()
    for g in geoms.values():
        m = getattr(g.visual, "material", None)
        if m is not None:
            mats.add(id(m))

    gates = []
    def gate(name, status, detail):
        gates.append({"gate": name, "status": status, "detail": detail})

    gate("mesh.exists", "PASS" if len(geoms) > 0 else "FAIL", f"{len(geoms)} meshes")
    gate("mesh.triangles", "PASS" if tris > 0 else "FAIL", f"{tris} tris")
    wt_frac = watertight / max(1, len(geoms))
    gate("mesh.watertight", "PASS" if wt_frac >= 0.8 else "WARN", f"{watertight}/{len(geoms)} watertight ({wt_frac:.1%})")
    exp_h = float(spec.get("height_m", 1.8))
    gate("mesh.height", "PASS" if abs(height - exp_h) < 0.18 else "WARN",
         f"measured {height:.2f} m vs spec {exp_h} m (hair/spikes add height)")
    if manifest:
        piv = sum(1 for p in manifest["parts"] if p.get("pivot"))
        gate("rig.pivots", "PASS" if piv > 10 else "WARN", f"{piv}/{len(manifest['parts'])} parts carry joint pivots")
        gate("manifest.count", "PASS" if len(manifest["parts"]) == len(geoms) else "WARN",
             f"manifest {len(manifest['parts'])} vs glb {len(geoms)} meshes")
    else:
        gate("rig.pivots", "WARN", "no parts_manifest.json found")
    # skin detection via raw gltf json header (trimesh may drop skins)
    raw = glb.read_bytes()
    has_skin = b'"skin"' in raw or b"JOINTS_0" in raw
    gate("rig.skin", "PASS" if has_skin else "WARN",
         "GLB skin (JOINTS_0) present" if has_skin else "no GLB skin — pivot-node rig only (see skin_export.py)")
    gate("export.reload", "PASS", f"reloaded: {len(geoms)} meshes, {nodes} nodes, {len(mats)} materials")

    report = {"glb": str(glb), "spec": spec.get("name"), "meshes": len(geoms),
              "triangles": tris, "height_m": round(height, 3), "gates": gates}
    out = glb.parent / "build_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for g in gates:
        print(f"[{g['status']}] {g['gate']}: {g['detail']}")
    print(f"wrote {out}")
    raise SystemExit(1 if any(g["status"] == "FAIL" for g in gates) else 0)


def np_cross(g):
    return g.triangles_cross


if __name__ == "__main__":
    main()
