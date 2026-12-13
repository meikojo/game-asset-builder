#!/usr/bin/env python3
"""Geometry core for procedural game assets (Blender-style, pure numpy).

Everything here mirrors what a Blender artist does by hand, in code:
  loft()          - elliptical cross-sections swept along a joint path
                    (== skin/extrude along curve; muscle bulges via profiles)
  bevel_box()     - cube with subdivided faces + Catmull-Clark -> rounded
                    hard-surface plate (== cube + bevel/subdiv modifiers)
  extrude_poly()  - 2D profile extruded with thickness (rifle stock, plates)
  sphere()        - UV sphere with radii (head/shoulders/joint blends)
  tube()          - flattened/radius-profiled sweep (bandana tails, straps)

Conventions: Y up, +Z forward (Unity), meters. Mesh = verts, quads, colors.
Normals are computed smooth (area-weighted vertex normals); hard-surface
parts keep flat faces because their grid verts are duplicated per face
where needed in bevel_box (smooth shading with creases at 90 deg sides
comes from the subdivision rounding, like Blender 'smooth by angle').
"""
import math
import numpy as np


class Mesh:
    def __init__(self, name="part"):
        self.name = name
        self.verts = []          # list[np.array(3)]
        self.quads = []          # list[tuple[int,int,int,int]]
        self.tris = []           # list[tuple[int,int,int]] (caps/fans)
        self.colors = []         # list[np.array(3)] 0..1
        self.uvs = []

    def add_vert(self, v, color, uv=(0.0, 0.0)):
        self.verts.append(np.asarray(v, float))
        self.colors.append(np.asarray(color, float) / 255.0 if max(color) > 1.01 else np.asarray(color, float))
        self.uvs.append(uv)
        return len(self.verts) - 1

    def transform(self, M):
        M = np.asarray(M, float)
        self.verts = [M @ np.append(v, 1.0) for v in self.verts[:3]] if False else \
            [(M @ np.array([v[0], v[1], v[2], 1.0]))[:3] for v in self.verts]

    def triangles(self):
        tris = list(self.tris)
        for a, b, c, d in self.quads:
            tris.append((a, b, c)); tris.append((a, c, d))
        return tris

    def vertex_normals(self):
        n = np.zeros((len(self.verts), 3))
        for tri in list(self.tris) + [t for a, b, c, d in self.quads for t in ((a, b, c), (a, c, d))]:
            if True:
                p0, p1, p2 = (self.verts[tri[0]], self.verts[tri[1]], self.verts[tri[2]])
                fn = np.cross(p1 - p0, p2 - p0)
                for i in tri:
                    n[i] += fn
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln < 1e-9] = 1
        return n / ln

    def tri_count(self):
        return len(self.quads) * 2 + len(self.tris)


def _norm(v):
    v = np.asarray(v, float)
    l = np.linalg.norm(v)
    return v / l if l > 1e-9 else np.array([0.0, 0.0, 1.0])


def frames_along(path):
    """Parallel-transport frames (side, up2) along a polyline."""
    pts = [np.asarray(p, float) for p in path]
    frames = []
    side = None
    for i, p in enumerate(pts):
        if i == 0:
            t = _norm(pts[1] - pts[0])
        elif i == len(pts) - 1:
            t = _norm(pts[-1] - pts[-2])
        else:
            t = _norm(pts[i + 1] - pts[i - 1])
        if side is None:
            ref = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            side = _norm(np.cross(t, ref))
        else:
            side = _norm(side - t * np.dot(side, t))
            if np.linalg.norm(side) < 1e-6:
                ref = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                side = _norm(np.cross(t, ref))
        up2 = _norm(np.cross(side, t))
        frames.append((_norm(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]), side, up2))
    return frames


def loft(name, path, radii, color, radial=14, color_end=None,
         arc=(0.0, 2 * math.pi), cap_start=True, cap_end=True, uv_v_scale=1.0, cap_extend=0.55,
         center_offsets=None, angle_bulges=None):
    """Sweep elliptical sections along `path`.

    radii: list of (rx, rz) or scalar per point (same length as path).
    arc: (start,end) in radians around section; partial arc = open shell
    (hair cap, bandana, vest shell). Full arc = closed tube with caps.
    color/color_end: RGB 0..255 (or 0..1) lerp along path; or list per point.
    center_offsets: per-ring (ox, oy) meters in frame (side, up2) — shifts the
    section center off the bone axis (biceps front, calf back).
    angle_bulges: per-ring list of (center_angle, width, gain) localized
    circumferential muscle bulges, or one global list for all rings.
    Angle convention matches the sweep: a=0 -> +side, a=pi/2 -> +up2.
    """
    m = Mesh(name)
    pts = [np.asarray(p, float) for p in path]
    fr = frames_along(pts)
    full = abs((arc[1] - arc[0]) - 2 * math.pi) < 1e-6
    seg = radial if full else radial
    # cumulative length for uv
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + float(np.linalg.norm(pts[i] - pts[i - 1])))

    def col_at(i):
        if isinstance(color, (list, tuple)) and color and isinstance(color[0], (list, tuple)):
            return color[i]
        if color_end is None:
            return color
        t = i / max(1, len(pts) - 1)
        c0 = np.array(color, float); c1 = np.array(color_end, float)
        if c0.max() <= 1.01 and c1.max() > 1.01:
            c0 = c0 * 255
        if c1.max() <= 1.01 and c0.max() > 1.01:
            c1 = c1 * 255
        return tuple((c0 * (1 - t) + c1 * t).tolist())

    def bulges_at(i):
        if angle_bulges is None:
            return []
        # per-ring form: list of lists (first element is a list, possibly empty);
        # global form: list of (angle, width, gain) tuples
        if angle_bulges and isinstance(angle_bulges[0], list):
            return angle_bulges[i] if i < len(angle_bulges) else []
        return angle_bulges

    rings = []
    for i, p in enumerate(pts):
        r = radii[i]
        rx, rz = (r, r * 0.92) if np.isscalar(r) else r
        _, side, up2 = fr[i]
        ox, oy = (center_offsets[i] if center_offsets else (0.0, 0.0))
        center = p + side * ox + up2 * oy
        bl = bulges_at(i)
        ring = []
        steps = seg if full else seg + 1  # full arc wraps index (watertight seam)
        for s in range(steps):
            a = arc[0] + (arc[1] - arc[0]) * (s / seg)
            factor = 1.0
            for ac, w, gain in bl:
                dang = (a - ac + math.pi) % (2 * math.pi) - math.pi
                factor += gain * math.exp(-(dang ** 2) / (2 * w * w))
            off = (side * (math.cos(a) * rx) + up2 * (math.sin(a) * rz)) * factor
            ring.append(m.add_vert(center + off, col_at(i), (s / seg, cum[i] * uv_v_scale)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for s in range(seg):
            a = rings[i][s]
            b = rings[i][(s + 1) % seg] if full else rings[i][s + 1]
            c = rings[i + 1][(s + 1) % seg] if full else rings[i + 1][s + 1]
            d = rings[i + 1][s]
            m.quads.append((a, d, c, b))  # outward winding for upward paths
    if full and cap_start:
        t0 = fr[0][0]
        r_start = radii[0] if np.isscalar(radii[0]) else radii[0][0]
        pole = m.add_vert(pts[0] - t0 * r_start * cap_extend, col_at(0), (0.5, 0))
        for s in range(seg):
            m.tris.append((pole, rings[0][s], rings[0][(s + 1) % seg]))
    if full and cap_end:
        te = fr[-1][0]
        re_ = radii[-1] if np.isscalar(radii[-1]) else radii[-1][0]
        pole = m.add_vert(pts[-1] + te * re_ * cap_extend, col_at(len(pts) - 1), (0.5, cum[-1]))
        last = rings[-1]
        for s in range(seg):
            m.tris.append((pole, last[(s + 1) % seg], last[s]))
    return m


def bulge_profile(n, base, bulges):
    """radius scalar list length n; bulges=[(center_t, width_t, gain)]"""
    out = []
    for i in range(n):
        t = i / max(1, n - 1)
        g = 1.0
        for c, w, gain in bulges:
            g += gain * math.exp(-((t - c) ** 2) / (2 * w * w))
        out.append(base * g)
    return out


def interp_path(p0, p1, n):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return [p0 + (p1 - p0) * (i / max(1, n - 1)) for i in range(n)]


def catmull_clark(mesh, iterations=1):
    """Subdivide quad mesh (Catmull-Clark), carrying vertex colors."""
    for _ in range(iterations):
        verts = mesh.verts
        # face points
        face_pts = []
        for q in mesh.quads:
            face_pts.append(np.mean([verts[i] for i in q], axis=0))
        cols_f = [tuple(np.mean([mesh.colors[i] for i in q], axis=0).tolist()) for q in mesh.quads]
        # edge points
        edge_map = {}
        def edge_pt(a, b):
            key = (min(a, b), max(a, b))
            if key not in edge_map:
                adj_faces = [qi for qi, q in enumerate(mesh.quads) if a in q and b in q]
                if len(adj_faces) == 2:
                    p = (verts[a] + verts[b] + face_pts[adj_faces[0]] + face_pts[adj_faces[1]]) / 4.0
                else:
                    p = (verts[a] + verts[b]) / 2.0
                edge_map[key] = (p, (np.array(mesh.colors[a]) + np.array(mesh.colors[b])) / 2.0)
            return edge_map[key]
        for q in mesh.quads:  # populate every edge point up front
            for e in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
                edge_pt(*e)
        # vertex rules: corner average of incident face pts & edge mids
        vert_faces = {i: [] for i in range(len(verts))}
        vert_edges = {i: [] for i in range(len(verts))}
        for qi, q in enumerate(mesh.quads):
            for v in q:
                vert_faces[v].append(qi)
            for e in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
                vert_edges[e[0]].append(e); vert_edges[e[1]].append(e)
        new_verts, new_cols, vmap = [], [], {}
        for i, v in enumerate(verts):
            fs = vert_faces[i]
            if len(fs) == 0:
                nv, nc = v, mesh.colors[i]
            elif len(fs) == 2:
                nv, nc = v, mesh.colors[i]  # boundary-ish: keep (rare in our closed meshes)
            else:
                fp = np.mean([face_pts[f] for f in fs], axis=0)
                qp = np.mean([ (verts[a] + verts[b]) / 2.0 for a, b in
                               [tuple(e) for e in vert_edges[i]] ], axis=0) if vert_edges[i] else v
                nv = (fp + 2 * qp + (len(fs) - 3) * v) / len(fs)
                nc = mesh.colors[i]
            vmap[i] = len(new_verts); new_verts.append(nv); new_cols.append(nc)
        new_quads = []
        fmap = []
        for qi in range(len(mesh.quads)):
            fmap.append(len(new_verts)); new_verts.append(face_pts[qi]); new_cols.append(cols_f[qi])
        emap = {}
        for (a, b), (p, c) in edge_map.items():
            emap[(a, b)] = len(new_verts); new_verts.append(p); new_cols.append(c)
        for qi, q in enumerate(mesh.quads):
            fp = fmap[qi]
            for i in range(4):
                a, b = q[i], q[(i + 1) % 4]
                e1 = emap[(min(a, b), max(a, b))]
                b2 = q[(i + 2) % 4]; c2 = q[(i + 3) % 4]
                e2 = emap[(min(b, b2), max(b, b2))]
                new_quads.append((vmap[a], e1, fp, emap[(min(c2, a), max(c2, a))]))
        mesh.verts, mesh.colors, mesh.quads = new_verts, new_cols, new_quads
        mesh.uvs = [(0.0, 0.0)] * len(new_verts)
    return mesh


def _cube_grid(size, seg=3):
    """Cube with seg x seg grid per face (verts duplicated per face)."""
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    m = Mesh("cube")
    faces = [
        # (axis, sign, u_axis, v_axis)
        (2, 1, 0, 1), (2, -1, 0, 1),
        (0, 1, 2, 1), (0, -1, 2, 1),
        (1, 1, 0, 2), (1, -1, 0, 2),
    ]
    half = [hx, hy, hz]
    welded = {}
    for axis, sign, ua, va in faces:
        idx = {}
        for j in range(seg + 1):
            for i in range(seg + 1):
                p = [0.0, 0.0, 0.0]
                p[axis] = sign * half[axis]
                p[ua] = -half[ua] + 2 * half[ua] * i / seg
                p[va] = -half[va] + 2 * half[va] * j / seg
                key = tuple(round(c, 6) for c in p)
                if key not in welded:
                    welded[key] = m.add_vert(p, (1, 1, 1), (i / seg, j / seg))
                idx[(i, j)] = welded[key]
        for j in range(seg):
            for i in range(seg):
                a, b = idx[(i, j)], idx[(i + 1, j)]
                c, d = idx[(i + 1, j + 1)], idx[(i, j + 1)]
                # winding handled by normal check at export for CC (CC keeps orientation if consistent)
                m.quads.append((a, b, c, d) if sign > 0 else (b, a, d, c))
    return m


def rot_matrix(euler_deg):
    x, y, z = [math.radians(a) for a in euler_deg]
    Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def apply_transform(mesh, center=(0, 0, 0), euler=(0, 0, 0), scale=1.0):
    R = rot_matrix(euler)
    c = np.asarray(center, float)
    s = scale if np.isscalar(scale) else np.array(scale, float)
    mesh.verts = [c + R @ (np.asarray(v, float) * s) for v in mesh.verts]
    return mesh


def bevel_box(name, size, color, center=(0, 0, 0), euler=(0, 0, 0), seg=3, subdiv=1, inflate=1.0):
    """Rounded hard-surface box: gridded cube + Catmull-Clark (Blender
    cube -> bevel/subdiv workflow). inflate compensates CC shrink."""
    sz = [s * inflate for s in size]
    m = _cube_grid(sz, seg=seg)
    # fix winding: ensure outward normals by checking face center vs normal
    m.colors = [np.array(color, float) / 255.0 if max(color) > 1.01 else np.array(color, float) for _ in m.verts]
    if subdiv:
        catmull_clark(m, subdiv)
    # orientation fix per quad (flip if normal points to center)
    fixed = []
    ctr = np.mean(m.verts, axis=0)
    for q in m.quads:
        p0, p1, p2 = m.verts[q[0]], m.verts[q[1]], m.verts[q[2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fc = np.mean([m.verts[i] for i in q], axis=0)
        fixed.append(q if np.dot(fn, fc - ctr) >= 0 else (q[0], q[3], q[2], q[1]))
    m.quads = fixed
    m.name = name
    return apply_transform(m, center, euler)


def sphere(name, center, radii, color, seg_w=16, seg_h=12, arc_phi=(0, 2 * math.pi)):
    m = Mesh(name)
    cx, cy, cz = center
    rx, ry, rz = radii
    full = abs((arc_phi[1] - arc_phi[0]) - 2 * math.pi) < 1e-6
    if full:
        # watertight: single pole verts + wrapped seam
        top = m.add_vert((cx, cy + ry, cz), color, (0.5, 1.0))
        rings = []
        for j in range(1, seg_h):
            phi = math.pi * j / seg_h
            ring = []
            for i in range(seg_w):
                th = 2 * math.pi * i / seg_w
                v = (cx + rx * math.sin(phi) * math.cos(th),
                     cy + ry * math.cos(phi),
                     cz + rz * math.sin(phi) * math.sin(th))
                ring.append(m.add_vert(v, color, (i / seg_w, j / seg_h)))
            rings.append(ring)
        bottom = m.add_vert((cx, cy - ry, cz), color, (0.5, 0.0))
        for i in range(seg_w):
            m.tris.append((top, rings[0][(i + 1) % seg_w], rings[0][i]))
            m.tris.append((bottom, rings[-1][i], rings[-1][(i + 1) % seg_w]))
        for j in range(len(rings) - 1):
            for i in range(seg_w):
                a, b = rings[j][i], rings[j][(i + 1) % seg_w]
                c, d = rings[j + 1][(i + 1) % seg_w], rings[j + 1][i]
                m.quads.append((a, b, c, d))
        return m
    rings = []
    for j in range(seg_h + 1):
        phi = math.pi * j / seg_h
        ring = []
        for i in range(seg_w + 1):
            th = arc_phi[0] + (arc_phi[1] - arc_phi[0]) * i / seg_w
            v = (cx + rx * math.sin(phi) * math.cos(th),
                 cy + ry * math.cos(phi),
                 cz + rz * math.sin(phi) * math.sin(th))
            ring.append(m.add_vert(v, color, (i / seg_w, j / seg_h)))
        rings.append(ring)
    for j in range(seg_h):
        for i in range(seg_w):
            a, b = rings[j][i], rings[j][i + 1]
            c, d = rings[j + 1][i + 1], rings[j + 1][i]
            m.quads.append((a, b, c, d))
    return m


def extrude_poly(name, pts2d, depth, color, center=(0, 0, 0), euler=(0, 0, 0)):
    """Extrude a simple (star-shaped) 2D polygon along +Z, centered."""
    m = Mesh(name)
    cen = np.mean(pts2d, axis=0)
    front, back = [], []
    for x, y in pts2d:
        front.append(m.add_vert((x, y, depth / 2), color, (0, 0)))
        back.append(m.add_vert((x, y, -depth / 2), color, (0, 0)))
    cf = m.add_vert((cen[0], cen[1], depth / 2), color, (0.5, 0.5))
    cb = m.add_vert((cen[0], cen[1], -depth / 2), color, (0.5, 0.5))
    n = len(pts2d)
    for i in range(n):
        j = (i + 1) % n
        m.quads.append((cf, front[j], front[i], front[j]))  # degenerate-safe replaced below
        m.quads[-1] = (cf, front[j], front[i], front[i])
        m.quads.append((cb, back[i], back[j], back[j]))
        m.quads.append((front[i], front[j], back[j], back[i]))
    # remove degenerate fan quads -> convert fans to triangles-as-quads (repeat first)
    clean = []
    for q in m.quads:
        if len(set(q)) >= 3:
            clean.append(q if len(set(q)) == 4 else (q[0], q[1], q[2], q[2]))
    m.quads = clean
    return apply_transform(m, center, euler)


def merge(meshes, name="merged"):
    out = Mesh(name)
    for m in meshes:
        base = len(out.verts)
        out.verts.extend(m.verts); out.colors.extend(m.colors); out.uvs.extend(m.uvs)
        out.quads.extend([tuple(base + i for i in q) for q in m.quads])
        out.tris.extend([tuple(base + i for i in t) for t in m.tris])
    return out


def write_obj(parts, obj_path, mtl_path):
    """parts: list of (Mesh, material_name, mtl_def dict rgb/metallic/roughness/emissive)"""
    lines = []
    mats = {}
    for mesh, mat, mtl in parts:
        mats[mat] = mtl
    with open(obj_path, "w", encoding="utf-8") as f:
        for mesh, mat, _ in parts:
            f.write(f"o {mesh.name}\n")
            for v in mesh.verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        offset = 0
        for mesh, mat, _ in parts:
            f.write(f"usemtl {mat}\n")
            for q in mesh.quads:
                idx = [offset + i + 1 for i in q]
                f.write(f"f {idx[0]} {idx[1]} {idx[2]} {idx[3]}\n")
            for t in mesh.tris:
                idx = [offset + i + 1 for i in t]
                f.write(f"f {idx[0]} {idx[1]} {idx[2]}\n")
            offset += len(mesh.verts)
    with open(mtl_path, "w", encoding="utf-8") as f:
        for mat, d in mats.items():
            rgb = d.get("rgb", (200, 200, 200))
            rgb = [c / 255.0 if c > 1.01 else c for c in rgb]
            f.write(f"newmtl {mat}\nKd {rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f}\n")
            if d.get("emissive"):
                e = d["emissive"]; e = [c / 255.0 if c > 1.01 else c for c in e]
                f.write(f"Ke {e[0]:.4f} {e[1]:.4f} {e[2]:.4f}\n")
            f.write(f"Ns {128 * (1 - d.get('roughness', 0.6)):.1f}\n\n")
