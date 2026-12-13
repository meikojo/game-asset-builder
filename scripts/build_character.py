#!/usr/bin/env python3
"""Build a stylized game character from a spec.json (see specs/).

Construction mirrors a Blender artist's blockout->sculpt->detail flow:
  body   : elliptical lofts along joint chains with muscle-bulge profiles
           (torso, neck, upper/fore limbs, thighs/shins), joint spheres
           blend elbows/knees/shoulders, head loft with jaw taper, ears,
           nose wedge, simple eyes/brows
  gear   : vest shell loft + beveled chest plates (subdiv boxes), collar,
           shoulder straps + buckles, belt + pouches, gloves, boots,
           armbands, thigh straps
  weapon : hard-surface rifle group (beveled receiver/mag/stock extrude,
           barrel + muzzle brake cylinders, emissive plasma core tubes)

Exports: .obj (+.mtl) always; .glb when `trimesh` is installed.
Prints a tri-count report vs typical game budgets.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from asset_lib import (Mesh, loft, sphere, bevel_box, extrude_poly, merge,
                       interp_path, bulge_profile, write_obj, apply_transform, frames_along)

P = lambda spec, k: spec["palette"][k]
J = lambda spec, k: np.array(spec["joints"][k], float)


def limb(spec, a, b, c, r0, r1, color, name, bulge_mid=0.0, seg=16, end_color=None):
    """Two-bone limb (shoulder->elbow->wrist style) as one smooth loft.
    a,b,c are world points; radii taper r0->elbow->r1 with a bulge on segment 1."""
    pts = []
    n1, n2 = 6, 5
    for i in range(n1):
        pts.append(np.array(a) + (np.array(b) - np.array(a)) * i / n1)
    for i in range(1, n2 + 1):
        pts.append(np.array(b) + (np.array(c) - np.array(b)) * i / n2)
    n = len(pts)
    radii = []
    total = n - 1
    for i in range(n):
        t = i / total
        r = r0 + (r1 - r0) * t
        # muscle bulge concentrated on first segment (biceps / thigh)
        seg1 = min(1.0, i / max(1, pts.index(list(b)) if False else n1))
        r *= 1.0 + bulge_mid * math.sin(math.pi * min(1.0, (i / max(1, n1)) * 0.92)) * (1 if i <= n1 else 0.35)
        radii.append((r, r * 0.9))
    col = color if end_color is None else [color] * n1 + [end_color] * (n - n1)
    return loft(name, pts, radii, col, radial=seg)


def seg_limb(name, a, b, r0, r1, color, bulge=0.0, bulge_center=0.4, n=10, radial=20,
             front_bulge=0.0, back_bulge=0.0, side_bulge=0.0, side_dir=None, front_offset=0.0):
    """Single bone segment loft (joint-to-joint) with gaussian muscle bulges.

    Anatomy (learned from procedural-body prior art: SMPL-style shape +
    CAPE garment shells): localized circumferential bulges for biceps /
    triceps / quads / calf heads, plus section-center offset along the
    frame's up2 (front for arms/legs in most poses) so muscle mass sits
    off the bone axis instead of inflating the whole tube.
    front_bulge/back_bulge/side_bulge are gains (0..~0.3); side_dir is a
    world direction for the side bulge (outer thigh, etc.)."""
    a, b = np.array(a, float), np.array(b, float)
    pts = [a + (b - a) * (i / (n - 1)) for i in range(n)]
    fr = frames_along(pts)

    def gauss(t, c, w=0.24):
        return math.exp(-((t - c) ** 2) / (2 * w * w))

    def ang_of(world_dir, i):
        _, side, up2 = fr[i]
        w = np.asarray(world_dir, float)
        return math.atan2(float(np.dot(w, up2)), float(np.dot(w, side)))

    radii, offsets, bulges = [], [], []
    for i in range(n):
        t = i / (n - 1)
        r = (r0 + (r1 - r0) * t) * (1.0 + bulge * gauss(t, bulge_center, 0.22))
        radii.append((r, r * 0.9))
        env = gauss(t, bulge_center, 0.24)
        offsets.append((0.0, front_offset * env))
        bl = []
        if front_bulge > 0:
            bl.append((ang_of((0, 0, 1), i), 0.8, front_bulge * env))
        if back_bulge > 0:
            bl.append((ang_of((0, 0, -1), i), 0.8, back_bulge * env))
        if side_bulge > 0 and side_dir is not None:
            bl.append((ang_of(side_dir, i), 0.75, side_bulge * env))
        bulges.append(bl)
    return loft(name, pts, radii, color, radial=radial, cap_extend=0.3,
                center_offsets=offsets, angle_bulges=bulges)


def wrinkle(mesh, amp=0.0016, freq=42.0, seed=0.0):
    """Cloth fold displacement along normals (deterministic sine fBm-ish).
    Small amplitude: reads as fabric irregularity, not surface damage."""
    if not mesh.verts:
        return mesh
    N = mesh.vertex_normals()
    out = []
    for v, nv in zip(mesh.verts, N):
        d = amp * (0.6 * math.sin(freq * (v[1] * 2.7 + v[0] * 1.3) + seed)
                   + 0.4 * math.sin(freq * 1.7 * (v[2] - v[1] * 0.6) + seed * 2.1))
        out.append(v + nv * d)
    mesh.verts = out
    return mesh


def short_tube(spec, center, direction, length, r0, r1, color, name, radial=14, flatten=1.0):
    c = np.array(center, float); d = np.array(direction, float); d = d / np.linalg.norm(d)
    pts = [c - d * length / 2, c, c + d * length / 2]
    radii = [(r0, r0 * flatten), ((r0 + r1) / 2, (r0 + r1) / 2 * flatten), (r1, r1 * flatten)]
    return loft(name, pts, radii, color, radial=radial, cap_extend=0.25)


def build(spec):
    muscle = spec.get("build", {}).get("muscle", 1.0)
    bulk = spec.get("build", {}).get("bulk", 1.0)
    det = spec.get("detail", {})  # early: hair/face sections read it too
    quality = spec.get("quality", "standard")  # draft|standard|high (see config/quality_profiles.json)
    scatter_on = quality != "draft"  # micro-detail scatter off at draft budget
    _anat_face = det.get("face") == "anatomical"  # full anatomical face stack (eyes/nose/mouth/teeth/tongue)
    parts = []  # (mesh, material, mtl_def)

    def add(mesh, mat, rgb=None, rough=0.65, metal=0.05, emissive=None, pivot=None):
        d = {"rgb": rgb if rgb is not None else P(spec, mat), "roughness": rough, "metallic": metal}
        if emissive:
            d["emissive"] = emissive
        if pivot is not None:  # rig pivot (world joint); GLB node origin = pivot
            d["pivot"] = [float(v) for v in np.asarray(pivot, float)]
        parts.append((mesh, mat, d))

    skin, skin_sh = P(spec, "skin"), P(spec, "skin_shadow")

    # ---- micro-detail scatter helpers (1000+-part density doctrine) ----
    def rivet(pos, name, pivot=None, axis=(0, 0, 1)):
        if not scatter_on:
            return
        p = np.array(pos, float); ax = np.array(axis, float); ax = ax / np.linalg.norm(ax)
        add(loft(name, [p - ax * 0.004, p + ax * 0.006], [(0.007, 0.007)] * 2, P(spec, "metal"),
                 radial=6, cap_extend=0.4), "metal", rough=0.3, metal=0.8, pivot=pivot)

    def stitch_line(p0, p1, n, prefix, mat="strap", pivot=None):
        if not scatter_on:
            return
        p0 = np.array(p0, float); p1 = np.array(p1, float)
        d = p1 - p0; ln = np.linalg.norm(d); dv = d / max(ln, 1e-9)
        yaw = math.degrees(math.atan2(-dv[2], dv[0])) if abs(dv[1]) < 0.7 else 0.0
        roll = math.degrees(math.atan2(dv[1], dv[0])) if abs(dv[1]) >= 0.7 else 0.0
        for i in range(n):
            c = p0 + d * ((i + 0.5) / n)
            dash = bevel_box(f"{prefix}{i}", (0.016, 0.005, 0.004), P(spec, mat),
                             center=tuple(c), euler=(0, yaw, roll), seg=1, subdiv=0, inflate=1.0)
            add(dash, mat, rough=0.85, pivot=pivot)

    # ---------- TORSO (skin base, vest shell will cover chest) ----------
    pelvis, chest, neck = J(spec, "pelvis"), J(spec, "chest"), J(spec, "neck")
    torso_path = [pelvis + np.array([0, -0.10, 0]), pelvis, pelvis + (chest - pelvis) * 0.35,
                  pelvis + (chest - pelvis) * 0.62, chest + np.array([0, -0.04, 0]),
                  chest + np.array([0, 0.05, 0]), chest + np.array([0, 0.09, 0])]
    torso_r = [(0.225 * bulk, 0.150 * bulk), (0.235 * bulk, 0.155 * bulk), (0.205 * bulk, 0.135 * bulk),
               (0.215 * bulk, 0.140 * bulk), (0.270 * bulk, 0.170 * bulk), (0.285 * bulk, 0.175 * bulk),
               (0.190 * bulk, 0.130 * bulk)]
    # anatomical circumferential bulges (angle: 0=+X side, pi/2=front, 3pi/2=back)
    F, B = math.pi / 2, 3 * math.pi / 2
    torso_bulges = [
        [(B, 0.6, 0.12)],
        [(B, 0.6, 0.10), (F, 0.5, 0.04)],
        [(F, 0.45, 0.07), (0.0, 0.5, 0.06), (math.pi, 0.5, 0.06)],
        [(1.22, 0.45, 0.10), (1.92, 0.45, 0.10)],
        [(1.13, 0.55, 0.16), (2.01, 0.55, 0.16), (4.01, 0.55, 0.10), (5.32, 0.55, 0.10)],
        [(1.13, 0.55, 0.18), (2.01, 0.55, 0.18), (4.01, 0.55, 0.10), (5.32, 0.55, 0.10)],
        [(B, 0.6, 0.08)],
    ]
    add(loft("Torso", torso_path, torso_r, P(spec, "vest_dark"), radial=24, cap_extend=0.10,
             angle_bulges=torso_bulges), "vest_dark", rough=0.55, metal=0.25)
    # skin V at neck/chest opening + neck tube
    add(loft("Neck", [chest + np.array([0, 0.04, 0.01]), chest + np.array([0, 0.14, 0.01]), neck + np.array([0, 0.07, 0])],
             [(0.098, 0.090), (0.088, 0.082), (0.082, 0.076)], skin, radial=14), "skin")
    # (skin V comes from the Neck loft + torso top ring; no extra patch)

    # ---------- HEAD ----------
    hc = J(spec, "head")
    hr = spec.get("extras", {}).get("head_radius", 0.115)
    hh = spec.get("extras", {}).get("head_height", 0.27)
    # loft profile along Y: chin -> crown, jaw taper low, brow, crown round
    prof = []
    for t, rr, zz in [(0.0, 0.45, -0.014), (0.05, 0.62, -0.012), (0.14, 0.82, -0.006), (0.26, 0.95, -0.001),
                      (0.40, 1.01, 0.003), (0.52, 1.02, 0.007), (0.64, 0.99, 0.006), (0.76, 0.92, -0.002),
                      (0.87, 0.76, -0.008), (0.95, 0.52, -0.014), (1.0, 0.30, -0.018)]:
        prof.append((rr, zz))
    head_path = [hc + np.array([0, -hh / 2 + hh * t, zz]) for t, (rr, zz) in
                 enumerate([p[0] for p in prof])] if False else [hc + np.array([0, -hh / 2 + hh * (i / (len(prof) - 1)), prof[i][1]]) for i in range(len(prof))]
    head_r = [(hr * rr, hr * rr * 0.92) for rr, _ in prof]
    _head_bulges = None
    if _anat_face:
        _head_bulges = [
            [],
            [(4.01, 0.6, 0.12), (5.32, 0.6, 0.12)],
            [(4.01, 0.55, 0.12), (5.32, 0.55, 0.12)],
            [(1.22, 0.5, 0.06), (1.92, 0.5, 0.06)],
            [(0.61, 0.5, 0.12), (2.53, 0.5, 0.12)],
            [(0.61, 0.55, 0.12), (2.53, 0.55, 0.12)],
            [],
            [(1.57, 0.6, 0.08), (0.0, 0.6, 0.05), (3.14, 0.6, 0.05)],
            [(0.0, 0.55, 0.05), (3.14, 0.55, 0.05)],
            [], [],
        ]
    add(loft("Head", head_path, head_r, skin, radial=18, angle_bulges=_head_bulges), "skin", rough=0.6)
    # ===== anatomical face stack (detail.face == "anatomical") =====
    # Layered eyes (lid shells / sclera / limbal / iris / pupil / catchlight /
    # lash line / caruncle), sculpted nose, complete mouth (cavity, tooth
    # rows, tongue, lips), detailed ears, nasolabial folds — after the
    # procedural-face prior art in references/research.md.
    if _anat_face:
        def _pal(k, fb):
            return P(spec, k) if k in spec["palette"] else fb

        def _addpart(mesh, matname, rgb, rough=0.55, metal=0.0, emissive=None):
            add(mesh, matname, rgb=rgb, rough=rough, metal=metal, emissive=emissive)

        for sgn, nm in ((-1, "R"), (1, "L")):
            ec = hc + np.array([sgn * hr * 0.38, hh * 0.02, hr * 0.80])
            _addpart(sphere(f"EyeBall{nm}", tuple(ec), (0.021, 0.021, 0.021), _pal("sclera", [242, 240, 235]), 14, 10),
                     "sclera", _pal("sclera", [242, 240, 235]), rough=0.25)
            _addpart(sphere(f"Limbal{nm}", tuple(ec + np.array([0, 0, 0.015])), (0.0125, 0.0125, 0.006), _pal("limbal", [38, 30, 26]), 12, 8),
                     "limbal", _pal("limbal", [38, 30, 26]), rough=0.3)
            gaze = np.array([-sgn * 0.0035, -0.001, 0.018])
            _addpart(sphere(f"Iris{nm}", tuple(ec + gaze), (0.0105, 0.0105, 0.005), _pal("iris", [74, 112, 158]), 12, 8),
                     "iris", _pal("iris", [74, 112, 158]), rough=0.25)
            _addpart(sphere(f"Pupil{nm}", tuple(ec + gaze + np.array([0, 0, 0.0045])), (0.0052, 0.0052, 0.003), _pal("pupil", [16, 14, 16]), 10, 6),
                     "pupil", _pal("pupil", [16, 14, 16]), rough=0.2)
            _addpart(sphere(f"Catch{nm}", tuple(ec + gaze + np.array([0.004, 0.004, 0.007])), (0.0026, 0.0026, 0.002), [255, 255, 255], 6, 4),
                     "catchlight", [255, 255, 255], rough=0.2, emissive=[255, 255, 255])
            add(sphere(f"LidUpper{nm}", tuple(ec + np.array([0, 0.010, -0.004])), (0.0235, 0.019, 0.020), skin, 14, 10), "skin")
            add(sphere(f"LidLower{nm}", tuple(ec + np.array([0, -0.011, -0.004])), (0.022, 0.016, 0.019), skin, 14, 10), "skin")
            lash_pts = [ec + np.array([math.sin(a) * 0.0215, 0.0095 + 0.003 * math.cos(a * 1.4), math.cos(a) * 0.0195])
                        for a in np.linspace(-1.15, 1.15, 6)]
            add(loft(f"Lash{nm}", lash_pts, [(0.0026, 0.0020)] * 6, P(spec, "hair"), radial=6, cap_extend=0.5), "hair", rough=0.9)
            _addpart(sphere(f"Caruncle{nm}", tuple(ec + np.array([-sgn * 0.019, -0.002, 0.012])), (0.005, 0.004, 0.004), _pal("tongue", [178, 98, 106]), 8, 6),
                     "tongue", _pal("tongue", [178, 98, 106]), rough=0.5)
            brow_pts = [hc + np.array([sgn * hr * 0.38 - sgn * 0.026, hh * 0.075, hr * 0.86]),
                        hc + np.array([sgn * hr * 0.38, hh * 0.098, hr * 0.91]),
                        hc + np.array([sgn * hr * 0.38 + sgn * 0.026, hh * 0.078, hr * 0.85])]
            add(loft(f"Brow{nm}", brow_pts, [(0.005, 0.004), (0.007, 0.005), (0.004, 0.003)], P(spec, "hair"), radial=8, cap_extend=0.4), "hair", rough=0.9)
            for bi, bp in enumerate(brow_pts):
                add(loft(f"BrowHair{nm}{bi}", [bp, bp + np.array([sgn * 0.004, 0.012, 0.004])],
                         [(0.0022, 0.0016), (0.0008, 0.0006)], P(spec, "hair"), radial=5, cap_extend=0.4), "hair", rough=0.9)
        # sculpted nose: bridge -> tip -> alars -> nostrils -> columella/sill
        add(loft("NoseBridgeA", [hc + np.array([0, hh * 0.16, hr * 0.86]), hc + np.array([0, hh * 0.04, hr * 0.97]),
                                 hc + np.array([0, -hh * 0.10, hr * 1.0])],
                 [(0.012, 0.011), (0.014, 0.012), (0.017, 0.014)], skin, radial=10, cap_extend=0.3), "skin")
        add(sphere("NoseTipA", tuple(hc + np.array([0, -hh * 0.16, hr * 0.97])), (0.019, 0.017, 0.018), skin, 12, 8), "skin")
        for sgn, nm in ((-1, "R"), (1, "L")):
            add(sphere(f"NoseAlar{nm}", tuple(hc + np.array([sgn * 0.017, -hh * 0.19, hr * 0.90])), (0.013, 0.010, 0.012), skin, 10, 8), "skin")
            add(sphere(f"Nostril{nm}", tuple(hc + np.array([sgn * 0.011, -hh * 0.215, hr * 0.88])), (0.0075, 0.0038, 0.006), skin_sh, 8, 6), "skin_shadow")
        add(sphere("Columella", tuple(hc + np.array([0, -hh * 0.20, hr * 0.93])), (0.008, 0.012, 0.008), skin, 8, 6), "skin")
        add(sphere("NoseSill", tuple(hc + np.array([0, -hh * 0.215, hr * 0.84])), (0.026, 0.011, 0.014), skin_sh, 10, 6), "skin_shadow")
        # complete mouth: dark cavity, tongue, individual teeth rows, lips
        mc = hc + np.array([0, -hh * 0.30, hr * 0.84])
        _addpart(sphere("MouthCavity", tuple(mc + np.array([0, -0.002, 0.004])), (0.033, 0.015, 0.018), _pal("mouth_dark", [42, 18, 20]), 12, 8),
                 "mouth_dark", _pal("mouth_dark", [42, 18, 20]), rough=0.9)
        _mouth_open = det.get("mouth_open", 0.0)  # 0=closed lips .. 1=gap showing teeth+tongue
        _addpart(sphere("Tongue", tuple(mc + np.array([0, -0.007 - 0.002 * _mouth_open, 0.012 + 0.007 * _mouth_open])), (0.024, 0.009, 0.027), _pal("tongue", [180, 98, 106]), 12, 8),
                 "tongue", _pal("tongue", [180, 98, 106]), rough=0.45)
        for ti in range(8):
            tx = -0.0245 + ti * 0.007
            tooth = bevel_box(f"ToothUp{ti}", (0.0062, 0.011, 0.004), _pal("teeth", [238, 235, 224]),
                              center=tuple(np.array([tx, mc[1] + 0.0075 + 0.004 * _mouth_open, mc[2] + 0.016 + 0.004 * _mouth_open - 5.5 * tx * tx])), seg=1, subdiv=0, inflate=1.0)
            _addpart(tooth, "teeth", _pal("teeth", [238, 235, 224]), rough=0.35)
        for ti in range(6):
            tx = -0.0175 + ti * 0.007
            tooth = bevel_box(f"ToothLow{ti}", (0.0058, 0.008, 0.004), _pal("teeth", [238, 235, 224]),
                              center=tuple(np.array([tx, mc[1] - 0.008 - 0.004 * _mouth_open, mc[2] + 0.010 + 0.004 * _mouth_open - 5.5 * tx * tx])), seg=1, subdiv=0, inflate=1.0)
            _addpart(tooth, "teeth", _pal("teeth", [238, 235, 224]), rough=0.35)

        def _lip_pts(y0, dip):
            pts = []
            for k in range(7):
                lx = -0.028 + k * (0.056 / 6)
                pts.append(np.array([lx, mc[1] + y0 - dip * math.exp(-(lx / 0.008) ** 2), mc[2] + 0.019 - 9.0 * lx * lx]))
            return pts

        _addpart(loft("LipUpper", _lip_pts(0.0115 + 0.005 * _mouth_open, 0.0032), [(0.0062, 0.0048)] * 7, _pal("lips", [172, 96, 100]), radial=8, cap_extend=0.4),
                 "lips", _pal("lips", [172, 96, 100]), rough=0.45)
        _addpart(loft("LipLower", _lip_pts(-0.0115 - 0.005 * _mouth_open, 0.0), [(0.0075, 0.0055)] * 7, _pal("lips", [172, 96, 100]), radial=8, cap_extend=0.4),
                 "lips", _pal("lips", [172, 96, 100]), rough=0.45)
        # jaw/chin masses + nasolabial folds + detailed ears
        add(sphere("JawA", tuple(hc + np.array([0, -hh * 0.34, -hr * 0.04])), (hr * 0.84, hh * 0.17, hr * 0.74), skin, 14, 10), "skin")
        add(sphere("ChinA", tuple(hc + np.array([0, -hh * 0.44, hr * 0.50])), (0.030, 0.026, 0.028), skin, 10, 8), "skin")
        for sgn, nm in ((-1, "R"), (1, "L")):
            add(loft(f"Nasolabial{nm}", [hc + np.array([sgn * 0.020, -hh * 0.20, hr * 0.86]),
                                        hc + np.array([sgn * 0.030, -hh * 0.26, hr * 0.84]),
                                        hc + np.array([sgn * 0.027, -hh * 0.30, hr * 0.82])],
                     [(0.0024, 0.0018)] * 3, skin_sh, radial=6, cap_extend=0.4), "skin_shadow")
            ec2 = hc + np.array([sgn * hr * 0.99, -hh * 0.02, -hr * 0.05])
            helix_pts = [ec2 + np.array([sgn * 0.008, math.sin(a) * 0.030, math.cos(a) * 0.024])
                         for a in np.linspace(-1.9, 1.9, 8)]
            add(loft(f"EarHelix{nm}", helix_pts, [(0.0045, 0.0038)] * 8, skin, radial=6, cap_extend=0.4), "skin")
            add(sphere(f"EarLobe{nm}", tuple(ec2 + np.array([sgn * 0.004, -0.030, 0.0])), (0.010, 0.014, 0.009), skin, 10, 8), "skin")
            add(sphere(f"EarInner{nm}", tuple(ec2 + np.array([sgn * 0.010, -0.002, 0.008])), (0.006, 0.013, 0.010), skin_sh, 8, 6), "skin_shadow")

    # ears (legacy simple version; anatomical ears live in the face block above)
    for sgn, nm in ((-1, "EarR"), (1, "EarL")):
        if not _anat_face:
            add(sphere(nm, tuple(hc + np.array([sgn * hr * 0.98, -0.01, 0.0])), (0.014, 0.028, 0.020), skin, 10, 8), "skin")
    # nose stack along rule-of-thirds landmarks (bridge -> tip -> base),
    # cheekbones / brow ridge / jaw / chin masses (prior-art face stack)
    # (nose bridge loft removed: protruded like a snout in 3/4 view)
    if not _anat_face:
        add(sphere("Nose", tuple(hc + np.array([0, -hh * 0.16, hr * 0.92])), (0.017, 0.016, 0.016), skin, 10, 8), "skin")
        add(sphere("NoseBase", tuple(hc + np.array([0, -hh * 0.21, hr * 0.84])), (0.027, 0.013, 0.016), skin_sh, 10, 8), "skin_shadow")
    # brow ridge + jaw/chin masses only — cheek/lip micro-lumps removed:
    # at game distance they read as noise lumps, not anatomy
    # (brow ridge sphere removed: lump under the bandana; brow boxes carry it)
    if not _anat_face:
        add(sphere("Jaw", tuple(hc + np.array([0, -hh * 0.34, -hr * 0.04])), (hr * 0.80, hh * 0.17, hr * 0.72), skin, 14, 10), "skin")
        add(sphere("Chin", tuple(hc + np.array([0, -hh * 0.44, hr * 0.50])), (0.030, 0.026, 0.028), skin, 10, 8), "skin")
        # mouth line (legacy simple face only)
        add(bevel_box("Mouth", (0.045, 0.009, 0.010), skin_sh,
                      center=tuple(hc + np.array([0, -hh * 0.30, hr * 0.88])), seg=2, subdiv=1, inflate=1.03), "skin_shadow")
    # (trapezius lumps removed: they read as collar bumps at game distance)
    # eyes + brows (stylized dark inserts) -- eyes sit ~55% up the head loft
    for sgn, nm in ((-1, "EyeR"), (1, "EyeL")):
        if _anat_face:
            continue
        add(sphere(nm, tuple(hc + np.array([sgn * hr * 0.38, hh * 0.02, hr * 0.88])), (0.017, 0.010, 0.010), P(spec, "hair"), 8, 6), "hair")
        brow = bevel_box("Brow" + nm[-1], (0.054, 0.010, 0.012), P(spec, "hair"),
                         center=tuple(hc + np.array([sgn * hr * 0.38, hh * 0.02 + 0.030, hr * 0.90])),
                         euler=(0, 0, -sgn * 14), seg=2, subdiv=1, inflate=1.05)
        add(brow, "hair")

    def head_rr_at(y_off):
        """Head profile radius factor at height y_off above head center."""
        t = (y_off + hh / 2) / hh
        pos = max(0.0, min(1.0, t)) * (len(prof) - 1)
        i0 = int(math.floor(pos)); i1 = min(i0 + 1, len(prof) - 1)
        return prof[i0][0] + (prof[i1][0] - prof[i0][0]) * (pos - i0)

    # hair: partial loft shell over back/sides (narrow face sector open)
    # + small crown cap covering the front-top hairline. Radii follow the
    # head profile so the shell hugs the skull at every height.
    hair_path, hair_r = [], []
    for i in range(7):
        # shell bottom edge sits INSIDE the bandana band span (hidden under
        # it): an edge crossing the band surface shows as black checker noise
        yo = hh * 0.22 + hh * 0.32 * (i / 6)
        hair_path.append(hc + np.array([0, yo, -0.006 - 0.010 * (i / 6)]))
        # layered offset discipline (learned from modeling prior work):
        # skin < hair shell (x1.06) < bandana (x1.14 / above crown cap x1.04)
        # -- near-coincident accessory surfaces z-fight into checker noise.
        rr = head_rr_at(yo) * 1.06 + 0.004
        hair_r.append((hr * rr, hr * rr * 0.97))
    add(loft("Hair", hair_path, hair_r, P(spec, "hair"), radial=18,
             arc=(math.radians(95), math.radians(445)), cap_start=False, cap_end=False),
        "hair", rough=0.85)
    add(sphere("HairTop", tuple(hc + np.array([0, hh * 0.34, -hr * 0.05])),
               (hr * 1.02, hh * 0.34, hr * 0.98), P(spec, "hair"), 16, 10), "hair", rough=0.85)
    # hair clumps: tapered swept tufts over crown/back/sides (chunky
    # stylized strands; bases above the bandana top so they never cross it)
    clump_dirs = [(-0.7, 0.75, -0.2), (-0.35, 1.0, -0.35), (0.05, 1.05, -0.2), (0.45, 0.95, -0.4),
                  (0.8, 0.7, -0.25), (-0.5, 0.55, -0.75), (0.0, 0.8, -0.7),
                  (0.55, 0.5, -0.8), (0.25, 1.0, 0.25), (-0.3, 0.95, 0.3)]
    for ci, (dx, dy, dz) in enumerate(clump_dirs):
        dvec = np.array([dx, dy, dz], float); dvec = dvec / np.linalg.norm(dvec)
        base = hc + np.array([dvec[0] * hr * 0.92, dvec[1] * hh * 0.50, dvec[2] * hr * 0.86])
        sway = np.array([0.012 * ((ci % 3) - 1), 0.0, -0.010])
        pts = [base, base + dvec * 0.045 + sway, base + dvec * 0.085 + sway * 1.8 + np.array([0, -0.008, 0])]
        radii = [(0.021, 0.013), (0.015, 0.009), (0.004, 0.003)]
        add(loft(f"HairClump{ci}", pts, radii, P(spec, "hair"), radial=8, cap_extend=0.35), "hair", rough=0.85, pivot=base)

    # hair strand field: hundreds of thin tapered strands over the scalp
    # (MLBB-style strand cards as geometry). Each strand pivots at its root
    # so the viewer can sway them with wind/body motion (secondary motion).
    if det.get("hair_strands", True):
        rng = np.random.default_rng(7)
        n_samp = {"draft": 350, "standard": 1400, "high": 2200}.get(quality, 1400)
        golden = math.pi * (3 - math.sqrt(5))
        made = 0
        for si in range(n_samp):
            yy = 1 - (si / max(1, n_samp - 1)) * 2  # 1..-1
            rr_ring = math.sqrt(max(0.0, 1 - yy * yy))
            th = golden * si
            dx, dy, dz = rr_ring * math.cos(th), yy, rr_ring * math.sin(th)
            if dy < 0.05:
                continue  # strands only on upper scalp (tight cut, no side halo)
            # face sector exclusion: no strands rooted on the front face
            # except a short fringe right at the crown front
            if dz > 0.30 and dy < 0.82:
                continue
            y_off = dy * hh * 0.52
            # bandana band covers front sector at its heights: skip strands
            # rooted in the band zone on the front (they'd pierce the band)
            if dz > 0.35 and hh * 0.16 < y_off < hh * 0.42:
                continue
            dvec = np.array([dx, dy, dz], float)
            base = hc + np.array([dvec[0] * hr * 0.97, y_off, dvec[2] * hr * 0.90])
            # length: short crown fringe, longer flowing back, tight sides
            if dz < -0.3:
                L = 0.10 + rng.uniform(0, 0.045)
            elif dz > 0.3:
                L = 0.038 + rng.uniform(0, 0.012)
            elif dy > 0.7:
                L = 0.05 + rng.uniform(0, 0.018)
            elif abs(dx) > 0.6:
                L = 0.045 + rng.uniform(0, 0.015)
            else:
                L = 0.07 + rng.uniform(0, 0.025)
            # flow direction: along scalp sweeping back; side strands hug
            # downward (never stick straight out sideways past the silhouette)
            if abs(dx) > 0.55 and dy < 0.55:
                flow = np.array([dvec[0] * 0.22, -0.38, dvec[2] * 0.30 - 0.30])
            else:
                flow = np.array([dvec[0] * 0.50, dvec[1] * 0.55 + 0.12, dvec[2] * 0.50 - 0.42])
            flow = flow / np.linalg.norm(flow)
            droop = np.array([0.0, -0.030 if dz < -0.3 else -0.006, 0.0])
            sway = np.array([rng.uniform(-0.005, 0.005), 0, rng.uniform(-0.004, 0.001)])
            pts = [base, base + flow * L * 0.55 + sway, base + flow * L + droop + sway * 2]
            radii = [(0.0042, 0.0030), (0.0032, 0.0022), (0.0012, 0.0009)]
            add(loft(f"HairStrand{made}", pts, radii, P(spec, "hair"), radial=5, cap_extend=0.3),
                "hair", rough=0.9, pivot=base)
            made += 1

    # bandana: full ring band across the forehead + tails flying back-side
    side = spec.get("extras", {}).get("bandana_tails_side", 1)
    band_cy = hc[1] + hh * 0.30
    band_path = [np.array([hc[0], band_cy - 0.035, hc[2]]), np.array([hc[0], band_cy, hc[2]]), np.array([hc[0], band_cy + 0.035, hc[2]])]
    # band radius follows the head profile at each ring height (a uniform
    # radius floats off the narrowing crown -- visible in profile renders)
    band_r = []
    for dy in (-0.035, 0.0, 0.035):
        y_off = hh * 0.30 + dy
        rr = head_rr_at(y_off) * 1.14
        # crown cap (HairTop sphere) surface at this height, if inside it
        cap_dy = (y_off - hh * 0.34) / (hh * 0.34)
        if abs(cap_dy) < 1.0:
            capr = 1.02 * math.sqrt(max(0.0, 1.0 - cap_dy ** 2))
            rr = max(rr, capr * 1.05)
        band_r.append((hr * rr, hr * rr * 0.99))
    if not spec.get("extras", {}).get("bandana", True):
        band_r = [(0.001, 0.001)] * 3  # bandana off: shrink the band away
    add(loft("Bandana", band_path, band_r, P(spec, "bandana"), radial=20, cap_start=False, cap_end=False), "bandana", rough=0.75)
    for k, (dy, sway) in enumerate(([(0.02, 0.16), (-0.05, 0.10)] if spec.get("extras", {}).get("bandana", True) else [])):
        # segmented cloth tail: 6 chained segments, pivot at each joint so
        # secondary motion propagates as a traveling wave (viewer)
        start = hc + np.array([side * hr * 0.9, dy, -hr * 0.55])
        raw = [start,
               start + np.array([side * 0.10, 0.03 - k * 0.05, -0.05]),
               start + np.array([side * (0.20 + sway * 0.3), 0.045 - k * 0.11, -0.09]),
               start + np.array([side * (0.28 + sway * 0.4), 0.01 - k * 0.15, -0.12])]
        # resample to 7 points along the polyline
        chain = [raw[0]]
        for a, b in zip(raw[:-1], raw[1:]):
            for tt in (0.5,):
                chain.append(a + (b - a) * tt)
            chain.append(b)
        chain = [raw[0]] + chain[1::2] + [raw[-1]] if len(chain) > 7 else chain
        # simpler: interpolate 7 points by arc length
        segs_pts = []
        total_len = 0.0
        cuml = [0.0]
        for a, b in zip(raw[:-1], raw[1:]):
            total_len += float(np.linalg.norm(b - a)); cuml.append(total_len)
        for i in range(7):
            want = min(total_len, total_len * i / 6)
            j = next((j for j in range(1, len(cuml)) if cuml[j] >= want), len(cuml) - 1)
            tt = (want - cuml[j - 1]) / max(1e-9, cuml[j] - cuml[j - 1])
            segs_pts.append(raw[j - 1] + (raw[j] - raw[j - 1]) * tt)
        for si in range(6):
            t0 = si / 6
            r0 = 0.030 * (1 - t0 * 0.75); r1 = 0.030 * (1 - (t0 + 1 / 6) * 0.75)
            add(loft(f"BandanaTail{k}Seg{si}", [segs_pts[si], segs_pts[si + 1]],
                     [(r0, r0 * 0.36), (r1, r1 * 0.36)], P(spec, "bandana"), radial=10, cap_extend=0.15),
                "bandana", rough=0.75, pivot=segs_pts[si])

    # ---------- ARMS (segmented rig: upper/fore/hand parts, pivot per joint) ----------
    sk_r, el_r, wr_r = J(spec, "shoulder_r"), J(spec, "elbow_r"), J(spec, "wrist_r")
    sk_l, el_l, wr_l = J(spec, "shoulder_l"), J(spec, "elbow_l"), J(spec, "wrist_l")
    det = spec.get("detail", {})
    for side_name, sgn, sh, el, wr in (("R", -1, sk_r, el_r, wr_r), ("L", 1, sk_l, el_l, wr_l)):
        arm_r0 = 0.068 * muscle * bulk
        fore_r = 0.052 * muscle
        # biceps front / triceps back mass, offset off the bone axis
        add(seg_limb(f"Arm{side_name}_upper", sh, el, arm_r0, fore_r * 1.05, skin, bulge=0.28, bulge_center=0.35,
                     front_bulge=0.22, back_bulge=0.16, front_offset=0.014),
            "skin", pivot=sh)
        # shoulder ring: profile-following collar blending deltoid into torso
        # (the armhole loop seen in retopo tutorials, as a lofted band)
        add(seg_limb(f"ShoulderRing{side_name}", sh - (el - sh) * 0.10, sh + (el - sh) * 0.18,
                     arm_r0 * 1.18, arm_r0 * 1.08, skin, bulge=0.06, bulge_center=0.4),
            "skin", pivot=sh)
        add(seg_limb(f"Arm{side_name}_fore", el, wr, fore_r * 1.02, 0.046 * muscle, skin, bulge=0.18, bulge_center=0.30,
                     front_bulge=0.18, back_bulge=0.10, front_offset=0.010),
            "skin", pivot=el)
        d = wr - el; d = d / np.linalg.norm(d)
        # elbow pad behind the joint (follows forearm pivot)
        add(sphere(f"ElbowPad{side_name}", tuple(el - d * 0.005 + np.array([0, 0, -0.038])),
                   (0.052, 0.058, 0.030), P(spec, "glove"), 10, 8), "glove", rough=0.8, pivot=el)
        # deltoid cap: board deltoids are the widest point of the silhouette
        add(sphere(f"Delt{side_name}", tuple(sh + (el - sh) * 0.10 + np.array([sgn * 0.015, -0.01, 0])),
                   (0.080 * muscle, 0.088 * muscle, 0.080 * muscle), skin, 14, 10), "skin", pivot=sh)
        # glove cuff on forearm end (fingerless: fingers stay skin)
        gpts = [wr - d * 0.07, wr - d * 0.02, wr + d * 0.03, wr + d * 0.07]
        grat = [(0.056 * muscle, 0.052 * muscle), (0.064 * muscle, 0.060 * muscle),
                (0.060 * muscle, 0.056 * muscle), (0.050 * muscle, 0.046 * muscle)]
        add(loft(f"Glove{side_name}", gpts, grat, P(spec, "glove"), radial=12, cap_extend=0.18), "glove", rough=0.8, pivot=el)
        # hand (mitten core) + thumb + curled fingers
        hc2 = wr + d * 0.055
        hand = loft(f"Hand{side_name}", [wr - d * 0.02, hc2, hc2 + d * 0.055],
                    [(0.045, 0.030), (0.050, 0.032), (0.038, 0.026)], P(spec, "glove"), radial=12)
        add(hand, "glove", rough=0.8, pivot=wr)
        add(sphere(f"Thumb{side_name}", tuple(hc2 + np.array([-sgn * 0.035, -0.01, 0.03])),
                   (0.016, 0.030, 0.016), P(spec, "glove"), 8, 6), "glove", rough=0.8, pivot=wr)
        if det.get("fingers", True):
            side_ax = np.cross(d, np.array([0, 0, 1.0]))
            if np.linalg.norm(side_ax) < 1e-4:
                side_ax = np.cross(d, np.array([1.0, 0, 0]))
            side_ax = side_ax / np.linalg.norm(side_ax)
            hand_end = wr + d * 0.105
            curl = det.get("finger_curl", 1.0)  # 0=extended (A-pose), 1=grip curl
            for fi, off in enumerate((-0.033, -0.011, 0.011, 0.033)):
                p0 = hand_end + side_ax * off
                p1 = p0 + d * 0.032
                p2 = p0 + d * 0.052 + np.array([0, 0, 0.018 * curl])
                p3 = p0 + d * (0.050 + 0.035 * (1 - curl)) + np.array([0, 0, 0.040 * curl])
                # two-bone finger: proximal (pivot wrist) + tip (pivot knuckle)
                add(loft(f"Finger{side_name}{fi}", [p0, p1, p2],
                         [(0.0115, 0.0105), (0.0105, 0.0095), (0.0095, 0.0085)], skin, radial=8, cap_extend=0.3),
                    "skin", pivot=wr)
                add(loft(f"FingerTip{side_name}{fi}", [p2, p3],
                         [(0.0090, 0.0080), (0.0065, 0.0055)], skin, radial=8, cap_extend=0.4),
                    "skin", pivot=p2)
        # NOTE: bicep strap band omitted -- a straight tube intersecting the
        # bulged tapered arm sheds cap spikes; needs a profile-following
        # loft (documented limitation in SKILL.md QA section).

    # ---------- LEGS (segmented rig: thigh/shin/boot parts, pivot per joint) ----------
    for side_name, sgn, hip, knee, ank in (("R", -1, J(spec, "hip_r"), J(spec, "knee_r"), J(spec, "ankle_r")),
                                            ("L", 1, J(spec, "hip_l"), J(spec, "knee_l"), J(spec, "ankle_l"))):
        # quads front + vastus side + hamstrings back; calf mass behind axis
        thigh_m = seg_limb(f"Leg{side_name}_thigh", hip, knee, 0.130 * bulk, 0.082, P(spec, "pants"),
                           bulge=0.20, bulge_center=0.35, front_bulge=0.20, back_bulge=0.13,
                           side_bulge=0.16, side_dir=(sgn, 0, 0), front_offset=0.012)
        add(wrinkle(thigh_m, 0.0016, 42.0, seed=sgn * 1.7), "pants", rough=0.85, pivot=hip)
        shin_m = seg_limb(f"Leg{side_name}_shin", knee, ank, 0.074, 0.048, P(spec, "pants"),
                          bulge=0.22, bulge_center=0.28, back_bulge=0.26, front_offset=-0.016)
        add(wrinkle(shin_m, 0.0014, 46.0, seed=sgn * 2.3), "pants", rough=0.85, pivot=knee)
        # outer seam stitching down thigh+shin (dash rows following the leg)
        stitch_line(hip + np.array([sgn * 0.128 * bulk, -0.03, 0]), knee + np.array([sgn * 0.088, 0.02, 0]),
                    7, f"SeamThigh{side_name}", mat="strap", pivot=hip)
        stitch_line(knee + np.array([sgn * 0.080, 0.0, 0]), ank + np.array([sgn * 0.060, 0.10, 0]),
                    7, f"SeamShin{side_name}", mat="strap", pivot=knee)
        add(sphere(f"Knee{side_name}", tuple(knee), (0.062, 0.062, 0.062), P(spec, "pants"), 12, 8),
            "pants", rough=0.85, pivot=knee)
        # knee pad on the front of the joint (follows shin pivot)
        kpad = bevel_box(f"KneePad{side_name}", (0.13, 0.15, 0.045), P(spec, "vest_dark"),
                         center=tuple(knee + np.array([0, 0.005, 0.060])), euler=(10, 0, 0), seg=2, subdiv=1, inflate=1.06)
        add(kpad, "vest_dark", rough=0.5, metal=0.3, pivot=knee)
        for ri, (rox, roy) in enumerate(((-0.045, 0.055), (0.045, 0.055), (-0.045, -0.055), (0.045, -0.055))):
            rivet(knee + np.array([rox, roy, 0.082]), f"KneeRivet{side_name}{ri}", pivot=knee, axis=(0, 0.17, 1))
        # thigh strap following the thigh radius profile (+ buckle at front)
        if det.get("thigh_strap", True):
            spts, srad = [], []
            for t in (0.40, 0.46, 0.52):
                spts.append(hip + (knee - hip) * t)
                rr = (0.130 * bulk + (0.082 - 0.130 * bulk) * t) * (1.0 + 0.20 * math.exp(-((t - 0.35) ** 2) / (2 * 0.22 ** 2))) * 1.07
                srad.append((rr, rr * 0.9))
            add(loft(f"ThighStrap{side_name}", spts, srad, P(spec, "strap"), radial=14, cap_extend=0.15),
                "strap", rough=0.85, pivot=hip)
            sp = spts[1]
            sbuck = bevel_box(f"ThighBuckle{side_name}", (0.055, 0.04, 0.025), P(spec, "metal"),
                              center=tuple(sp + np.array([0, 0, srad[1][1] + 0.008])), euler=(8, 0, 0), seg=1, subdiv=0, inflate=1.05)
            add(sbuck, "metal", rough=0.3, metal=0.8, pivot=hip)
        # boot: tall ankle shaft + foot box with toe bevel (ankle pivot)
        add(short_tube(spec, ank + np.array([0, 0.13, 0]), np.array([0, 1, 0]), 0.30, 0.060, 0.064,
                       P(spec, "boot"), f"BootShaft{side_name}", radial=12), "boot", rough=0.7, pivot=ank)
        if det.get("boot_laces", True):  # lace rungs down the shaft front
            for li in range(5):
                ly = ank[1] + 0.04 + li * 0.05
                lace = bevel_box(f"Lace{side_name}{li}", (0.062, 0.012, 0.012), P(spec, "dark_metal"),
                                 center=tuple(np.array([ank[0], ly, ank[2] + 0.056])), seg=1, subdiv=0, inflate=1.0)
                add(lace, "dark_metal", rough=0.8, pivot=ank)
                for ei, ex in enumerate((-0.038, 0.038)):
                    rivet(np.array([ank[0] + ex, ly, ank[2] + 0.058]), f"Eyelet{side_name}{li}_{ei}", pivot=ank)
        foot = bevel_box(f"Boot{side_name}", (0.118, 0.088, 0.30), P(spec, "boot"),
                         center=tuple(ank + np.array([0, -0.055, 0.050])), euler=(0, sgn * 6, 0), seg=3, subdiv=1, inflate=1.06)
        add(foot, "boot", rough=0.65, pivot=ank)
        for ti in range(6):  # sole tread blocks
            tread = bevel_box(f"Tread{side_name}{ti}", (0.105, 0.016, 0.030), P(spec, "dark_metal"),
                              center=tuple(ank + np.array([0, -0.095, -0.045 + ti * 0.048])), seg=1, subdiv=0, inflate=1.0)
            add(tread, "dark_metal", rough=0.85, pivot=ank)
        # side pouch only (a full thigh strap tube reads as tape on a tapered leg)
        tc = hip + (knee - hip) * 0.38
        pouch = bevel_box(f"ThighPouch{side_name}", (0.07, 0.16, 0.11), P(spec, "strap"),
                          center=tuple(tc + np.array([sgn * 0.13, -0.02, 0.0])), euler=(0, 0, sgn * 4), seg=2, subdiv=1, inflate=1.08)
        add(pouch, "strap", rough=0.85, pivot=hip)

    # ---------- VEST / GEAR ----------
    vest_path = [pelvis + np.array([0, 0.02, 0]), pelvis + (chest - pelvis) * 0.45, chest + np.array([0, 0.02, 0]), chest + np.array([0, 0.10, 0])]
    vest_r = [(0.25 * bulk, 0.175 * bulk), (0.245 * bulk, 0.170 * bulk), (0.305 * bulk, 0.195 * bulk), (0.260 * bulk, 0.168 * bulk)]
    vest_r = [(rx * 0.93, rz * 0.93) for rx, rz in vest_r]  # vest narrower than deltoids (board silhouette)
    vest_m = loft("VestShell", vest_path, vest_r, P(spec, "vest"), radial=22, cap_extend=0.08,
                  angle_bulges=[[], [(1.13, 0.55, 0.10), (2.01, 0.55, 0.10)],
                                [(1.13, 0.55, 0.12), (2.01, 0.55, 0.12)], [(math.pi / 2, 0.5, 0.05)]])
    add(wrinkle(vest_m, 0.0011, 36.0, seed=0.7), "vest", rough=0.45, metal=0.35)
    # chest front plates: CURVED shell plates following the torso ellipse
    # (double-walled arc shells with rim thickness), not flat boxes stuck on.
    def plate_shell(nm, a0, a1):
        rings_c = [vest_path[1], vest_path[1] + (vest_path[2] - vest_path[1]) * 0.5,
                   vest_path[2], vest_path[3]]
        rings_r = [vest_r[1], ((vest_r[1][0] + vest_r[2][0]) / 2, (vest_r[1][1] + vest_r[2][1]) / 2),
                   vest_r[2], vest_r[3]]
        steps = 8
        m = Mesh(nm)
        grids = []
        for scale in (1.06, 1.0):  # outer, inner
            grid = []
            for C, (rx, rz) in zip(rings_c, rings_r):
                row = []
                for s in range(steps + 1):
                    a = a0 + (a1 - a0) * s / steps
                    row.append(m.add_vert(C + np.array([math.cos(a) * rx * scale, 0, math.sin(a) * rz * scale]),
                                          P(spec, "vest_dark"), (s / steps, 0)))
                grid.append(row)
            grids.append(grid)
        for ri in range(len(rings_c) - 1):
            for s in range(steps):
                a, b = grids[0][ri][s], grids[0][ri][s + 1]
                c, d = grids[0][ri + 1][s + 1], grids[0][ri + 1][s]
                m.quads.append((a, d, c, b))
                a2, b2 = grids[1][ri][s], grids[1][ri][s + 1]
                c2, d2 = grids[1][ri + 1][s + 1], grids[1][ri + 1][s]
                m.quads.append((a2, b2, c2, d2))
        for ri in range(len(rings_c) - 1):  # side rims
            for s_edge in (0, steps):
                m.quads.append((grids[0][ri][s_edge], grids[1][ri][s_edge],
                                grids[1][ri + 1][s_edge], grids[0][ri + 1][s_edge]))
        for s in range(steps):  # top/bottom rims
            m.quads.append((grids[0][0][s], grids[0][0][s + 1], grids[1][0][s + 1], grids[1][0][s]))
            m.quads.append((grids[0][-1][s], grids[1][-1][s], grids[1][-1][s + 1], grids[0][-1][s + 1]))
        return m

    for dx, nm, tilt in ((-0.11, "PlateR", -6), (0.11, "PlateL", 6)):
        eu = (-8, -dx * 60, tilt * 0.4)
        # his right pec (x<0): arc 95..160 deg; his left pec: arc 20..85 deg
        a0, a1 = (math.radians(95), math.radians(160)) if dx < 0 else (math.radians(20), math.radians(85))
        add(plate_shell(nm, a0, a1), "vest_dark", rough=0.4, metal=0.4)
        for si, dy in enumerate((0.085, 0.0, -0.085)):
            pass  # trim bars removed: read as a grille slat over the curved shell
        pc = chest + np.array([dx, -0.06, 0.220])
        for ri, (rox, roy) in enumerate(((-0.075, 0.105), (0.075, 0.105), (-0.075, -0.105), (0.075, -0.105))):
            rivet(pc + np.array([rox, roy, 0]), f"{nm}Rivet{ri}", axis=(0, 0.14, 1))
        # stitched perimeter (double row) on the plate front face plane
        for row, (hw, hh_) in enumerate(((0.085, 0.105), (0.070, 0.090))):
            zf = 0.220
            stitch_line(chest + np.array([dx - hw, -0.06 + hh_, zf]), chest + np.array([dx + hw, -0.06 + hh_, zf]),
                        6, f"St{nm}T{row}", mat="strap")
            stitch_line(chest + np.array([dx - hw, -0.06 - hh_, zf]), chest + np.array([dx + hw, -0.06 - hh_, zf]),
                        6, f"St{nm}B{row}", mat="strap")
            stitch_line(chest + np.array([dx - hw, -0.06 - hh_, zf]), chest + np.array([dx - hw, -0.06 + hh_, zf]),
                        5, f"St{nm}L{row}", mat="strap")
            stitch_line(chest + np.array([dx + hw, -0.06 - hh_, zf]), chest + np.array([dx + hw, -0.06 + hh_, zf]),
                        5, f"St{nm}R{row}", mat="strap")
    # abdomen plate + MOLLE webbing straps (detail pass)
    abd = bevel_box("AbdPlate", (0.24, 0.13, 0.035), P(spec, "vest_dark"),
                    center=tuple(chest + np.array([0, -0.24, 0.185])), euler=(-12, 0, 0), seg=2, subdiv=1, inflate=1.05)
    add(abd, "vest_dark", rough=0.45, metal=0.35)
    for i, dy in enumerate((-0.15, -0.23)):
        ms = bevel_box(f"Molle{i}", (0.30, 0.028, 0.014), P(spec, "strap"),
                       center=tuple(chest + np.array([0, dy, 0.205])), euler=(-8, 0, 0), seg=2, subdiv=1, inflate=1.05)
        add(ms, "strap", rough=0.85)
    # back plate (seen in back-view references)
    bplate = bevel_box("BackPlate", (0.30, 0.28, 0.04), P(spec, "vest_dark"),
                       center=tuple(chest + np.array([0, -0.05, -0.195])), euler=(8, 0, 0), seg=3, subdiv=1, inflate=1.04)
    add(bplate, "vest_dark", rough=0.45, metal=0.35)
    for ri, (rox, roy) in enumerate(((-0.12, 0.11), (0.0, 0.11), (0.12, 0.11), (-0.12, -0.11), (0.0, -0.11), (0.12, -0.11))):
        rivet(chest + np.array([rox, -0.05 + roy, -0.215]), f"BackRivet{ri}", axis=(0, -0.14, -1))
    # MOLLE vertical webbing straps, front + back
    for vi in range(6):
        vx = -0.125 + vi * 0.05
        mv = bevel_box(f"MolleV{vi}", (0.018, 0.11, 0.012), P(spec, "strap"),
                       center=tuple(chest + np.array([vx, -0.19, 0.208])), euler=(-8, 0, 0), seg=1, subdiv=0, inflate=1.03)
        add(mv, "strap", rough=0.85)
        mvb = bevel_box(f"MolleVB{vi}", (0.018, 0.11, 0.012), P(spec, "strap"),
                        center=tuple(chest + np.array([vx, -0.05, -0.218])), euler=(8, 0, 0), seg=1, subdiv=0, inflate=1.03)
        add(mvb, "strap", rough=0.85)
    # backpack (exploded-board reference): pack body + lid + front pocket +
    # side pouches + emissive strip; rigid to chest
    if spec.get("extras", {}).get("backpack"):
        pack = bevel_box("Backpack", (0.30, 0.38, 0.14), P(spec, "strap"),
                         center=tuple(chest + np.array([0, -0.04, -0.275])), euler=(4, 0, 0), seg=3, subdiv=1, inflate=1.05)
        add(pack, "strap", rough=0.85, pivot=chest)
        lid = bevel_box("BackpackLid", (0.28, 0.10, 0.15), P(spec, "vest_dark"),
                        center=tuple(chest + np.array([0, 0.17, -0.275])), euler=(4, 0, 0), seg=2, subdiv=1, inflate=1.05)
        add(lid, "vest_dark", rough=0.6, pivot=chest)
        pocket = bevel_box("BackpackPocket", (0.20, 0.18, 0.05), P(spec, "vest_dark"),
                           center=tuple(chest + np.array([0, -0.10, -0.355])), euler=(4, 0, 0), seg=2, subdiv=1, inflate=1.05)
        add(pocket, "vest_dark", rough=0.6, pivot=chest)
        strip = bevel_box("BackpackGlow", (0.055, 0.16, 0.016), P(spec, "glow_blue") if "glow_blue" in spec["palette"] else P(spec, "glow"),
                          center=tuple(chest + np.array([0, -0.02, -0.385])), euler=(4, 0, 0), seg=1, subdiv=0, inflate=1.0)
        add(strip, "glow_blue" if "glow_blue" in spec["palette"] else "glow", rough=0.3, metal=0.0,
            emissive=P(spec, "glow_blue") if "glow_blue" in spec["palette"] else P(spec, "glow"), pivot=chest)
        for sgn2, nm in ((-1, "BackpackPouchR"), (1, "BackpackPouchL")):
            bp = bevel_box(nm, (0.07, 0.16, 0.12), P(spec, "strap"),
                           center=tuple(chest + np.array([sgn2 * 0.20, -0.08, -0.275])), euler=(4, 0, sgn2 * 3), seg=2, subdiv=1, inflate=1.06)
            add(bp, "strap", rough=0.85, pivot=chest)
    # chest glow accents (small emissive strips on the vest front sides)
    if spec.get("extras", {}).get("chest_glow") and "glow_blue" in spec["palette"]:
        for sgn2, nm in ((-1, "ChestGlowR"), (1, "ChestGlowL")):
            cg = bevel_box(nm, (0.05, 0.014, 0.012), P(spec, "glow_blue"),
                           center=tuple(chest + np.array([sgn2 * 0.185, 0.03, 0.205])), euler=(-8, -sgn2 * 20, 0), seg=1, subdiv=0, inflate=1.0)
            add(cg, "glow_blue", rough=0.3, metal=0.0, emissive=P(spec, "glow_blue"))
    collar = loft("Collar", [chest + np.array([0, 0.08, 0]), chest + np.array([0, 0.14, 0])],
                  [(0.21 * bulk, 0.150 * bulk), (0.185 * bulk, 0.132 * bulk)], P(spec, "strap"), radial=16,
                  arc=(math.radians(125), math.radians(415)), cap_start=False, cap_end=False)
    add(collar, "strap", rough=0.85)
    # shoulder straps + buckles
    for sgn, nm in ((-1, "StrapR"), (1, "StrapL")):
        sh = J(spec, "shoulder_r" if sgn < 0 else "shoulder_l")
        top = chest + np.array([sgn * 0.16, 0.13, 0.02])
        strap = bevel_box(nm, (0.075, 0.30, 0.03), P(spec, "strap"),
                          center=tuple((top + chest + np.array([sgn * 0.05, -0.10, 0.16])) / 2 + np.array([0, 0, 0.02])),
                          euler=(12, 0, sgn * -18), seg=2, subdiv=1, inflate=1.06)
        add(strap, "strap", rough=0.85)
        buck = bevel_box(nm + "Buckle", (0.05, 0.04, 0.03), P(spec, "metal"),
                         center=tuple(chest + np.array([sgn * 0.15, 0.04, 0.19])), euler=(0, 0, sgn * -10), seg=2, subdiv=1, inflate=1.05)
        add(buck, "metal", rough=0.3, metal=0.8)
    # belt + front/side pouches + buckle
    belt = loft("Belt", [pelvis + np.array([0, -0.03, 0]), pelvis + np.array([0, 0.05, 0])],
                [(0.252 * bulk, 0.172 * bulk), (0.252 * bulk, 0.172 * bulk)], P(spec, "strap"), radial=20)
    add(belt, "strap", rough=0.85)
    # belt loops around the belt ellipse (front arc + sides)
    for li, ang in enumerate((-1.2, -0.6, -0.25, 0.25, 0.6, 1.2, math.pi / 2, -math.pi / 2)):
        lx = math.sin(ang) * 0.255 * bulk; lz = math.cos(ang) * 0.175 * bulk
        loop = bevel_box(f"BeltLoop{li}", (0.030, 0.10, 0.016), P(spec, "strap"),
                         center=tuple(pelvis + np.array([lx, 0.01, lz])), euler=(0, -math.degrees(ang), 0), seg=1, subdiv=0, inflate=1.03)
        add(loop, "strap", rough=0.85, pivot=pelvis)
    for dx, nm in ((-0.13, "PouchBR"), (0.0, "PouchBC"), (0.13, "PouchBL")):
        if nm == "PouchBC":
            continue
        p = bevel_box(nm, (0.09, 0.11, 0.05), P(spec, "strap"),
                      center=tuple(pelvis + np.array([dx, -0.09, 0.155])), euler=(6, dx * 40, 0), seg=2, subdiv=1, inflate=1.08)
        add(p, "strap", rough=0.85, pivot=pelvis)
        # pouch flap + buckle (secondary detail, bounces with pelvis pivot)
        flap = bevel_box(nm + "Flap", (0.09, 0.045, 0.018), P(spec, "vest_dark"),
                         center=tuple(pelvis + np.array([dx, -0.045, 0.185])), euler=(6, dx * 40, 0), seg=1, subdiv=0, inflate=1.03)
        add(flap, "vest_dark", rough=0.7, pivot=pelvis)
        pb = bevel_box(nm + "Buckle", (0.03, 0.025, 0.014), P(spec, "metal"),
                       center=tuple(pelvis + np.array([dx, -0.065, 0.195])), euler=(6, dx * 40, 0), seg=1, subdiv=0, inflate=1.03)
        add(pb, "metal", rough=0.3, metal=0.8, pivot=pelvis)
    for sgn, nm in ((-1, "PouchSR"), (1, "PouchSL")):
        p = bevel_box(nm, (0.06, 0.14, 0.11), P(spec, "strap"),
                      center=tuple(pelvis + np.array([sgn * 0.25, -0.06, 0.02])), euler=(0, 0, sgn * 3), seg=2, subdiv=1, inflate=1.08)
        add(p, "strap", rough=0.85, pivot=pelvis)
        flap = bevel_box(nm + "Flap", (0.018, 0.05, 0.11), P(spec, "vest_dark"),
                         center=tuple(pelvis + np.array([sgn * 0.285, -0.015, 0.02])), euler=(0, 0, sgn * 3), seg=1, subdiv=0, inflate=1.03)
        add(flap, "vest_dark", rough=0.7, pivot=pelvis)
    buck = bevel_box("BeltBuckle", (0.11, 0.07, 0.04), P(spec, "metal"),
                     center=tuple(pelvis + np.array([0, 0.0, 0.175])), seg=2, subdiv=1, inflate=1.05)
    add(buck, "metal", rough=0.3, metal=0.8)

    # ---------- RIFLE ----------
    if not spec.get("weapon", {}).get("enabled", True):
        return parts
    r = spec["rifle"]
    stock_end = np.array(r["stock_end"], float); muzzle_end = np.array(r["muzzle_end"], float)
    axis = (muzzle_end - stock_end); L = float(np.linalg.norm(axis)); axis = axis / L
    # frame: x=axis, z = world-ish front, y = up-ish
    zax = np.array([0, 0, 1.0]); zax = zax - axis * np.dot(zax, axis); zax = zax / np.linalg.norm(zax)
    yax = np.cross(zax, axis)
    def R_pt(along, up, side):
        return stock_end + axis * along + yax * up + zax * side
    def rifle_box(nm, along, up, side, size, mat, extra_euler=(0, 0, 0), seg=2, subdiv=1):
        m = bevel_box(nm, size, P(spec, mat), center=tuple(R_pt(along, up, side)), seg=seg, subdiv=subdiv, inflate=1.05)
        # bevel_box built axis-aligned; rotate: local X->axis. Rebuild via transform matrix:
        M = np.eye(4); M[:3, :3] = np.column_stack([axis, yax, zax])
        # undo center placement trick: rebuild fresh at origin then transform
        m2 = bevel_box(nm, size, P(spec, mat), center=(0, 0, 0), seg=seg, subdiv=subdiv, inflate=1.05)
        verts = []
        # apply extra euler in local space then frame
        from asset_lib import rot_matrix
        Re = rot_matrix(extra_euler)
        ctr = R_pt(along, up, side)
        m2.verts = [ctr + M[:3, :3] @ (Re @ v) for v in m2.verts]
        add(m2, mat, rough=0.35 if mat == "rifle" else 0.5, metal=0.55 if mat != "glow" else 0.1,
            emissive=P(spec, "glow") if mat == "glow" else None)
        return m2
    # receiver (long axis X in local)
    rifle_box("RifleReceiver", L * 0.52, 0, 0, (L * 0.72, 0.115, 0.070), "rifle", seg=3)
    rifle_box("RifleTop", L * 0.55, 0.068, 0, (L * 0.5, 0.035, 0.045), "rifle_dark")
    # barrel + muzzle brake (lofts along axis)
    b0, b1 = R_pt(L * 0.80, 0.01, 0), R_pt(L * 1.0, 0.01, 0)
    add(loft("Barrel", [b0, (b0 + b1) / 2, b1], [(0.030, 0.030)] * 3, P(spec, "dark_metal"), radial=12), "dark_metal", rough=0.35, metal=0.7)
    add(loft("MuzzleBrake", [R_pt(L * 0.96, 0.01, 0), R_pt(L * 1.05, 0.01, 0)],
             [(0.042, 0.042), (0.046, 0.046)], P(spec, "rifle_dark"), radial=12), "rifle_dark", rough=0.35, metal=0.6)
    # glowing plasma core: exposed tube along receiver side (+front) with ring segments
    add(loft("PlasmaCore", [R_pt(L * 0.42, 0, 0.045), R_pt(L * 0.68, 0, 0.045)],
             [(0.024, 0.020), (0.024, 0.020)], P(spec, "glow"), radial=10), "glow", rough=0.3, metal=0.0, emissive=P(spec, "glow"))
    for i, al in enumerate((0.46, 0.55, 0.64)):
        rifle_box(f"CoreRing{i}", L * al, 0, 0.045, (0.028, 0.062, 0.030), "rifle_dark")
    # curved magazine (3 angled segments), grip, foregrip
    for i, (al, up, ang) in enumerate(((0.40, -0.09, 8), (0.395, -0.16, 20), (0.38, -0.225, 32))):
        rifle_box(f"MagSeg{i}", L * al, up, 0, (0.075, 0.11, 0.055), "rifle_dark", extra_euler=(0, 0, ang))
    rifle_box("Grip", L * 0.24, -0.10, 0, (0.06, 0.17, 0.05), "dark_metal", extra_euler=(0, 0, 24))
    rifle_box("Foregrip", L * 0.74, -0.09, 0, (0.055, 0.15, 0.05), "dark_metal", extra_euler=(0, 0, 12))
    # stock: L-frame from beveled boxes (rear bar + butt plate), reads
    # as a skeletal stock in silhouette (extruded paddle was rejected in QA)
    rifle_box("StockBar", L * 0.07, 0.015, 0, (L * 0.22, 0.05, 0.045), "rifle")
    rifle_box("StockButt", L * -0.045, -0.025, 0, (0.045, 0.15, 0.055), "rifle_dark")
    rifle_box("StockSkid", L * 0.02, -0.085, 0, (L * 0.14, 0.035, 0.04), "rifle_dark", extra_euler=(0, 0, -8))
    rifle_box("StockBrace", L * 0.055, -0.030, 0, (L * 0.20, 0.032, 0.04), "rifle", extra_euler=(0, 0, 30))
    # sight nub
    rifle_box("Sight", L * 0.62, 0.12, 0, (0.05, 0.05, 0.03), "dark_metal")
    # dark detail panels break up the purple slab (front shroud + side plate + mag stripe)
    rifle_box("Shroud", L * 0.78, -0.01, 0.028, (L * 0.20, 0.085, 0.028), "rifle_dark")
    rifle_box("SidePlate", L * 0.30, 0.02, 0.038, (L * 0.16, 0.070, 0.016), "rifle_dark")
    rifle_box("MagStripe", L * 0.40, -0.15, 0.030, (0.020, 0.12, 0.010), "glow")
    # cooling vents along the shroud + layered receiver overlays
    for i in range(10):
        rifle_box(f"Vent{i}", L * (0.70 + i * 0.019), 0.045, 0.030, (0.010, 0.045, 0.012), "dark_metal", seg=1, subdiv=0)
    for i, al in enumerate((0.34, 0.52, 0.70)):
        rifle_box(f"Overlay{i}", L * al, -0.02, 0.042, (L * 0.13, 0.075, 0.010), "rifle_dark", seg=1, subdiv=0)

    # ---- detail pass: panel lines, rail slots, trigger guard, screws, muzzle ----
    if det.get("weapon_detail", True):
        for i, al in enumerate((0.30, 0.50, 0.70)):  # panel grooves on receiver front face
            rifle_box(f"PanelLine{i}", L * al, 0.0, 0.037, (0.012, 0.095, 0.006), "rifle_dark", seg=1, subdiv=0)
        for i in range(6):  # rail slots along the top rail
            rifle_box(f"RailSlot{i}", L * (0.36 + i * 0.055), 0.082, 0, (0.030, 0.018, 0.052), "dark_metal", seg=1, subdiv=0)
        rifle_box("ChargeHandle", L * 0.17, 0.075, 0, (0.055, 0.028, 0.065), "dark_metal", seg=1, subdiv=0)
        # trigger guard: flattened arc tube under the receiver
        guard_pts = [R_pt(L * 0.315 + math.cos(a) * 0.045, -0.055 - math.sin(a) * 0.045, 0)
                     for a in (math.pi * k / 5 for k in range(6))]
        add(loft("TriggerGuard", guard_pts, [(0.009, 0.007)] * len(guard_pts), P(spec, "dark_metal"), radial=8),
            "dark_metal", rough=0.4, metal=0.6)
        # receiver screws (short cylinders along the front face normal)
        for i, al in enumerate((0.25, 0.45, 0.65, 0.85)):
            add(loft(f"Screw{i}", [R_pt(L * al, 0.03, 0.034), R_pt(L * al, 0.03, 0.046)],
                     [(0.009, 0.009)] * 2, P(spec, "metal"), radial=8), "metal", rough=0.3, metal=0.8)
        # muzzle prongs + inner glow
        for i, (du, ds) in enumerate(((0.038, 0), (-0.038, 0), (0, 0.038), (0, -0.038))):
            rifle_box(f"Prong{i}", L * 1.03, 0.01 + du, ds, (0.07, 0.016, 0.016), "rifle_dark", seg=1, subdiv=0)
        add(loft("MuzzleGlow", [R_pt(L * 0.99, 0.01, 0), R_pt(L * 1.06, 0.01, 0)],
                 [(0.017, 0.017)] * 2, P(spec, "glow"), radial=10), "glow", rough=0.3, metal=0.0, emissive=P(spec, "glow"))

    return parts


def export_glb(parts, out_path):
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual import TextureVisuals
    scene = trimesh.Scene()
    for mesh, mat, d in parts:
        verts = np.array(mesh.verts)
        faces = np.array(mesh.triangles())
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        rgb = np.array(d["rgb"], float)
        if rgb.max() <= 1.01:
            rgb = rgb * 255
        bc = [int(c) for c in rgb.tolist()] + [255]
        mat_kwargs = dict(baseColorFactor=bc,
                          metallicFactor=float(d.get("metallic", 0.0)),
                          roughnessFactor=float(d.get("roughness", 0.6)))
        if d.get("emissive"):
            e = np.array(d["emissive"], float)
            e = (e / 255.0 if e.max() > 1.01 else e).tolist()
            try:
                mat_kwargs["emissiveFactor"] = e
            except Exception:
                pass
        tm.visual = TextureVisuals(uv=np.array(mesh.uvs), material=PBRMaterial(**mat_kwargs))
        if d.get("pivot") is not None:
            # GLB node origin at the joint; geometry stored joint-local so
            # engines/viewers can rotate the node to animate the bone.
            pv = np.array(d["pivot"], float)
            tm.apply_translation(-pv)
            scene.add_geometry(tm, node_name=mesh.name,
                               transform=trimesh.transformations.translation_matrix(pv))
        else:
            scene.add_geometry(tm, node_name=mesh.name)
    scene.export(str(out_path), file_type="glb")


def categorize_part(name):
    """Map builder part names to Character Forge layers (spec section 1)."""
    if name.startswith(("Hair", "Bandana", "Spike")):
        return "hair", "head", "rigid"
    if name.startswith(("Eye", "Brow", "Nose", "Lip", "Mouth", "Cheek", "Jaw", "Chin", "Ear")):
        return "face", "head", "rigid"
    if name.startswith(("Plate", "BackPlate", "AbdPlate", "VestShell", "KneePad", "Trim", "KneeRivet")):
        bone = "calf_L" if name.endswith("L") else "calf_R"
        if "Knee" not in name:
            bone = "chest"
        return "armor", bone, "rigid"
    if name.startswith(("Rifle", "Barrel", "Muzzle", "Mag", "Grip", "Foregrip", "Stock", "Sight",
                        "Shroud", "SidePlate", "Vent", "Overlay", "Prong", "Screw", "Trigger", "Charge",
                        "CoreRing", "PlasmaCore")):
        return "weapon", "hand_R", "rigid"
    if name.startswith(("Pouch", "Belt", "Strap", "Molle", "ThighStrap", "ThighBuckle", "ThighPouch")):
        bone = "thigh_L" if name.endswith("L") else "thigh_R"
        if name.startswith(("Belt", "Molle")):
            bone = "pelvis"
        return "gear", bone, "rigid"
    if name.startswith(("Boot", "Lace", "Eyelet", "Tread")):
        return "clothing", "foot_L" if name.endswith("L") or "L" in name[4:6] else "foot_R", "rigid"
    if name.startswith("Arm") or name.startswith(("Glove", "Hand", "Thumb", "Finger", "Delt", "ShoulderRing", "ElbowPad")):
        return "body", "upper_arm_R" if "R" in name else "upper_arm_L", "skinned"
    if name.startswith("Leg") or name.startswith(("Knee", "Seam")):
        return "clothing", "thigh_R" if "R" in name else "thigh_L", "skinned"
    if name.startswith(("Head", "Neck", "Trap", "Torso")):
        return "body", "head" if name.startswith("Head") else "spine_02", "skinned"
    return "body", "root", "rigid"


def write_manifest(parts, spec, out_dir):
    """Emit parts_manifest.json + assumptions.json (evidence-labeled)."""
    conf_default = spec.get("evidence_default", "cross_verified")
    entries = []
    for mesh, mat, d in parts:
        cat, bone, deform = categorize_part(mesh.name)
        # BACK-plate / back-hair details are inference unless back refs exist
        conf = conf_default
        if "Back" in mesh.name and spec.get("views", {}).get("back") is None and "Replica" not in spec.get("name", ""):
            conf = "inferred"
        entries.append({
            "id": mesh.name, "category": cat, "parent_bone": bone,
            "deformation": deform, "replaceable": cat in ("armor", "gear", "weapon", "clothing"),
            "material": mat, "triangles": mesh.tri_count(),
            "pivot": d.get("pivot"), "source_confidence": conf,
        })
    manifest = {"character_id": spec.get("name", "character"), "layer_order": ["body", "clothing", "armor", "gear", "hair", "face", "weapon"],
                "parts": entries}
    (out_dir / "parts_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assumptions = spec.get("assumptions", [
        {"part": "legs_below_crop", "status": "inferred",
         "reason": "Reference portrait crops the legs; full-body generated front reference used when available, otherwise standard anatomy proportions.",
         "needs_review": True},
        {"part": "back_details", "status": "inferred",
         "reason": "Back construction (back plate, rear straps) modeled from generated back reference when present, else plausible completion.",
         "needs_review": True},
        {"part": "face_features", "status": "inferred",
         "reason": "Facial features are stylized masses placed by rule-of-thirds landmarks, not a sculpted facial topology.",
         "needs_review": False},
    ])
    (out_dir / "assumptions.json").write_text(json.dumps({"assumptions": assumptions}, indent=2), encoding="utf-8")
    print(f"wrote parts_manifest.json ({len(entries)} parts) + assumptions.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    parts = build(spec)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.spec).parent.parent / "output" / spec["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    total = sum(m.tri_count() for m, _, _ in parts)
    print(f"parts={len(parts)} triangles={total}")
    write_manifest(parts, spec, out_dir)
    for m, mat, _ in parts:
        print(f"  {m.name:16s} mat={mat:10s} tris={m.tri_count():6d} verts={len(m.verts)}")
    write_obj(parts, out_dir / f"{spec['name']}.obj", out_dir / f"{spec['name']}.mtl")
    print(f"wrote {out_dir / (spec['name'] + '.obj')}")
    try:
        export_glb(parts, out_dir / f"{spec['name']}.glb")
        print(f"wrote {out_dir / (spec['name'] + '.glb')}")
    except Exception as e:
        print(f"GLB export skipped ({e}); OBJ is the fallback")


if __name__ == "__main__":
    main()
