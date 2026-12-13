#!/usr/bin/env python3
"""Sculpt-fit pass: dense subdivision + silhouette-guided deformation.

The pipeline builds a structured base mesh; this pass does what a sculptor
does on top of it:
  1. Densify body/clothing parts (midpoint subdivision, x16 per 2 iters).
  2. For each height band, scale the part's cross-section so its width
     matches the measured silhouette width from the front reference
     (and depth from the side reference) — smoothed over bands so the
     surface flows instead of stepping.
  3. Fine fiber/cloth displacement along normals (sub-mm).

Usage:
  python sculpt_fit.py specs/hero_forge.json \
      --front specs/forge_front_analysis.json \
      --side specs/hero_ref_side_a_analysis.json \
      --iters 2
Outputs <Name>_Sculpt.glb next to the normal build output.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
import build_character as bc

SCULPT_PREFIXES = ("Torso", "VestShell", "Neck", "Head", "Arm", "Leg", "Hand", "Delt",
                   "ShoulderRing", "Trap", "Jaw", "Chin", "Brow", "Cheek", "Nose", "Ear")
EXCLUDE_SUBSTR = ("Rivet", "Stitch", "Seam", "Lace", "Eyelet", "Tread", "Vent", "Overlay",
                  "Screw", "Prong", "Strand", "Clump", "Molle", "Trim", "Buckle", "Flap")


def silhouette_curve(analysis, height_m):
    """Return (v_samples, halfwidth_m, fill) smoothed, v=0 top .. 1 bottom."""
    rows = analysis["silhouette_rows"]
    aspect = analysis["aspect_w_h"]
    width_m = aspect * height_m
    vs = np.linspace(0, 1, 201)
    hw = np.zeros_like(vs); fill = np.ones_like(vs)
    rv = np.array([r["v"] for r in rows]); rw = np.array([r["width_u"] for r in rows]) * width_m / 2
    rf = np.array([r["fill"] for r in rows])
    hw = np.interp(vs, rv, rw)
    fill = np.interp(vs, rv, rf)
    # smooth (moving average)
    for arr in (hw,):
        k = 15
        padded = np.pad(arr, k // 2, mode="edge")
        arr[:] = np.convolve(padded, np.ones(k) / k, mode="valid")[:len(arr)]
    return vs, hw, fill


def band_of(y, top):
    return np.clip((top - y) / max(top, 1e-6), 0, 1)


def smooth_factors(values_by_band, bands_n=201, win=15):
    v = np.asarray(values_by_band, float)
    k = win
    padded = np.pad(v, k // 2, mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")[:len(v)]


def sculpt_part(tm, name, front_curve, side_curve, top_y, spec_joints):
    verts = np.array(tm.vertices, float)
    if len(verts) == 0:
        return tm
    vs_f, hw_f, fill_f = front_curve
    vs_s, hw_s, _ = side_curve

    def curve_at(curve_vs, curve_hw, v):
        return np.interp(v, curve_vs, curve_hw)

    v_all = band_of(verts[:, 1], top_y)
    # per-band current extents (max |x| from part centroid x, and |z|)
    cx = float(np.median(verts[:, 0])); cz = float(np.median(verts[:, 2]))
    nb = 201
    band_idx = np.clip((v_all * (nb - 1)).astype(int), 0, nb - 1)
    cur_x = np.zeros(nb); cur_z = np.zeros(nb)
    for b in range(nb):
        sel = band_idx == b
        if sel.any():
            cur_x[b] = np.max(np.abs(verts[sel, 0] - cx)) + 1e-6
            cur_z[b] = np.max(np.abs(verts[sel, 2] - cz)) + 1e-6
    # forward-fill empty bands
    for arr in (cur_x, cur_z):
        last = arr[arr > 0][0] if (arr > 0).any() else 0.1
        for b in range(nb):
            if arr[b] > 0:
                last = arr[b]
            else:
                arr[b] = last

    is_leg = name.startswith("Leg")
    # front silhouette at torso bands includes the arms hanging beside the
    # torso, and at head bands includes hair/bandana tails — per-part
    # fractions below account for that (measured, not guessed-inflate)
    k_front = 0.62 if name.startswith(("Torso", "Vest")) else (0.78 if name.startswith("Head") else 0.82)
    tgt_x = np.array([curve_at(vs_f, hw_f, b / (nb - 1)) * k_front for b in range(nb)])
    if is_leg:
        # silhouette width spans both legs: per-leg target from fill ratio
        tgt_x = tgt_x * np.array([curve_at(vs_f, fill_f, b / (nb - 1)) for b in range(nb)]) * 0.82
    fx = smooth_factors(np.clip(tgt_x / cur_x, 0.82, 1.18))
    # depth fit only for central parts (torso/head/neck/vest)
    apply_depth = name.startswith(("Torso", "Vest", "Head", "Neck"))
    if apply_depth and side_curve is not None:
        tgt_z = np.array([curve_at(vs_s, hw_s, b / (nb - 1)) * (0.60 if name.startswith(("Torso", "Vest")) else 0.80)
                          for b in range(nb)])
        fz = smooth_factors(np.clip(tgt_z / cur_z, 0.85, 1.15))
    else:
        fz = np.ones(nb)

    scale_x = fx[band_idx]; scale_z = fz[band_idx]
    new = verts.copy()
    new[:, 0] = cx + (verts[:, 0] - cx) * scale_x
    new[:, 2] = cz + (verts[:, 2] - cz) * scale_z

    # fine fiber displacement along normals (subtle, deterministic)
    tm2 = trimesh.Trimesh(vertices=new, faces=np.array(tm.faces), process=False)
    try:
        nrm = np.array(tm2.vertex_normals)
        d = (0.0009 * np.sin(new[:, 1] * 130.0 + new[:, 0] * 40.0)
             + 0.0006 * np.sin(new[:, 2] * 110.0 - new[:, 1] * 60.0))
        new = new + nrm * d[:, None]
    except Exception:
        pass
    tm2.vertices = new
    return tm2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--front", required=True)
    ap.add_argument("--side", default=None)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    parts = bc.build(spec)
    # measured top for v-mapping
    all_y = np.concatenate([np.array(m.verts)[:, 1] for m, _, _ in parts if len(m.verts)])
    top_y = float(all_y.max())
    front_ana = json.loads(Path(args.front).read_text(encoding="utf-8"))
    front_curve = silhouette_curve(front_ana, top_y)
    side_curve = None
    if args.side:
        side_ana = json.loads(Path(args.side).read_text(encoding="utf-8"))
        side_curve = silhouette_curve(side_ana, top_y)

    scene = trimesh.Scene()
    total_tris = 0
    sculpted = 0
    for mesh, mat, d in parts:
        tm = trimesh.Trimesh(vertices=np.array(mesh.verts), faces=np.array(mesh.triangles()), process=False)
        is_sculpt = any(mesh.name.startswith(p) for p in SCULPT_PREFIXES) and not any(s in mesh.name for s in EXCLUDE_SUBSTR)
        if is_sculpt and len(tm.faces) > 0:
            for _ in range(args.iters):
                tm = trimesh.remesh.subdivide(tm.vertices, tm.faces)
                tm = trimesh.Trimesh(vertices=tm[0], faces=tm[1], process=False)
            tm = sculpt_part(tm, mesh.name, front_curve, side_curve, top_y, spec["joints"])
            sculpted += 1
        total_tris += len(tm.faces)
        # restore PBR material (subdivision drops visuals -> grey clay otherwise)
        try:
            from trimesh.visual.material import PBRMaterial
            from trimesh.visual import TextureVisuals
            rgb = np.array(d["rgb"], float)
            bc_ = [int(c) for c in (rgb if rgb.max() > 1.01 else rgb * 255).tolist()] + [255]
            mk = dict(baseColorFactor=bc_, metallicFactor=float(d.get("metallic", 0.0)),
                      roughnessFactor=float(d.get("roughness", 0.6)))
            if d.get("emissive"):
                e = np.array(d["emissive"], float)
                mk["emissiveFactor"] = (e / 255.0 if e.max() > 1.01 else e).tolist()
            uv = np.array(mesh.uvs, dtype=np.float32)
            if len(uv) != len(tm.vertices):
                uv = np.zeros((len(tm.vertices), 2), dtype=np.float32)
            tm.visual = TextureVisuals(uv=uv, material=PBRMaterial(**mk))
        except Exception:
            pass
        # pivot handling for GLB node transforms (match build_character.export_glb)
        if d.get("pivot") is not None:
            pv = np.array(d["pivot"], float)
            tm.apply_translation(-pv)
            scene.add_geometry(tm, node_name=mesh.name,
                               transform=trimesh.transformations.translation_matrix(pv))
        else:
            scene.add_geometry(tm, node_name=mesh.name)
    out = Path(args.out) if args.out else Path(args.spec).parent.parent / "output" / spec["name"] / f"{spec['name']}_Sculpt.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(out))
    print(f"sculpted {sculpted} parts, total tris={total_tris} -> {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
