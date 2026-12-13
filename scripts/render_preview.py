#!/usr/bin/env python3
"""Software-render a built character (front / 3-4 / side) + QA metrics.

No GPU/GL needed: painter's-algorithm rasterizer over OpenCV fillPoly,
lambert shading from smooth vertex normals, vertex colors.

Outputs next to --out:
  *_front.png *_threequarter.png *_side.png
  *_compare.png  (source | render | silhouette overlay, if --source given)
  *_metrics.json (front silhouette IoU inside the visible crop region)
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import build_character as bc


def look_basis(cam, target):
    cam = np.array(cam, float); target = np.array(target, float)
    f = target - cam; f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0, 1, 0])); r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f, cam


def render(parts, cam, target, size=900, world_h=2.0):
    r, u, f, camv = look_basis(cam, target)
    img = np.full((size, size, 3), 28, np.uint8)
    tris = []
    L = np.array([-0.45, 0.75, 0.65]); L = L / np.linalg.norm(L)
    for mesh, mat, d in parts:
        V = np.array(mesh.verts)
        if len(V) == 0:
            continue
        C = np.array(mesh.colors)[:, :3]
        if C.max() <= 1.01:
            base = np.array(d["rgb"], float)
            base = base / 255.0 if base.max() > 1.01 else base
            C = np.tile(base, (len(V), 1))
        N = mesh.vertex_normals()
        rel = V - camv
        xs = rel @ r; ys = rel @ u; zs = rel @ f
        scale = size / world_h
        px = xs * scale + size / 2
        py = size / 2 - ys * scale
        for a, b, c in mesh.triangles():
            if zs[a] < 0.05 and zs[b] < 0.05 and zs[c] < 0.05:
                continue
            fn = (N[a] + N[b] + N[c]) / 3.0
            shade = 0.38 + 0.62 * max(0.0, float(np.dot(fn, L)))
            col = (C[a] + C[b] + C[c]) / 3.0 * shade
            if d.get("emissive"):
                e = np.array(d["emissive"], float)
                e = e / 255.0 if e.max() > 1.01 else e
                col = np.clip(col * 0.35 + e * 0.75, 0, 1)
            depth = (zs[a] + zs[b] + zs[c]) / 3.0
            pts = np.array([[px[a], py[a]], [px[b], py[b]], [px[c], py[c]]], np.int32)
            tris.append((depth, pts, tuple((np.clip(col, 0, 1) * 255).astype(int)[::-1].tolist())))
    tris.sort(key=lambda t: -t[0])
    for _, pts, col in tris:
        cv2.fillPoly(img, [pts], col)
    return img


def silhouette(parts, cam, target, size=512, world_h=2.0, y_range=(0.0, 2.0)):
    r, u, f, camv = look_basis(cam, target)
    mask = np.zeros((size, size), np.uint8)
    tris = []
    for mesh, mat, d in parts:
        V = np.array(mesh.verts)
        rel = V - camv
        xs = rel @ r; ys = rel @ u; zs = rel @ f
        scale = size / world_h
        px = xs * scale + size / 2
        py = size / 2 - ys * scale
        for a, b, c in mesh.triangles():
            depth = (zs[a] + zs[b] + zs[c]) / 3.0
            pts = np.array([[px[a], py[a]], [px[b], py[b]], [px[c], py[c]]], np.int32)
            tris.append((depth, pts))
    tris.sort(key=lambda t: -t[0])
    for _, pts in tris:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--source", default=None, help="reference image for compare/IoU")
    ap.add_argument("--analysis", default=None, help="*_analysis.json from analyze_image.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--visible-bottom-m", type=float, default=0.55,
                    help="world Y at bottom of source crop (legs cut off in image)")
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    parts = bc.build(spec)
    out = Path(args.out) if args.out else Path(args.spec).parent.parent / "output" / spec["name"]
    out.mkdir(parents=True, exist_ok=True)
    # measured top from geometry (spec height_m is nominal; hair/spikes add)
    _all = np.vstack([np.array(m.verts) for m, _, _ in parts if len(m.verts)])
    H = float(_all[:, 1].max() - _all[:, 1].min()) + float(_all[:, 1].min())
    center = np.array([0.0, H * 0.52, 0.0])

    views = {
        "front": (center + np.array([0, 0.05, 6.0]), center),
        "threequarter": (center + np.array([2.6, 0.45, 4.2]), center),
        "side": (center + np.array([6.0, 0.05, 0.3]), center),
    }
    for name, (cam, tgt) in views.items():
        img = render(parts, cam, tgt, size=900, world_h=H * 1.12)
        cv2.imwrite(str(out / f"{spec['name']}_{name}.png"), img)
        print(f"wrote {spec['name']}_{name}.png")

    metrics = {}
    if args.source and args.analysis:
        ana = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
        src = np.array(Image.open(args.source).convert("RGB"))
        bb = ana["bbox_px"]
        src_crop = src[bb["y0"]:bb["y1"] + 1, bb["x0"]:bb["x1"] + 1]
        src_mask = np.array(Image.open(str(Path(args.source).with_name(Path(args.source).stem + "_mask.png"))).convert("L"))
        src_mask_crop = src_mask[bb["y0"]:bb["y1"] + 1, bb["x0"]:bb["x1"] + 1]
        # render silhouette in same ortho framing: height H*1.12 canvas, crop to visible y-range
        S = 1024
        # front ortho: world y in [visible_bottom, H] maps to source v in [0,1]
        cam = center + np.array([0, 0.05, 6.0])
        rmask = silhouette(parts, cam, center, size=S, world_h=H * 1.12)
        # row for world y: canvas center = H*0.52+ (target y), scale S/(H*1.12)
        scale = S / (H * 1.12)
        def row_of(y):
            return int(S / 2 - (y - center[1]) * scale)
        r_top, r_bot = row_of(H), row_of(args.visible_bottom_m)
        r_crop = rmask[r_top:r_bot]
        # resize source mask to render crop size for IoU
        sm = cv2.resize(src_mask_crop, (r_crop.shape[1], r_crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        rm = r_crop > 0
        # align horizontally by bbox center-x, search small shifts for best IoU
        best = (0.0, 0)
        for dx in range(-80, 81, 4):
            shifted = np.roll(rm, dx, axis=1)
            inter = (shifted & sm).sum(); union = (shifted | sm).sum()
            iou = inter / max(1, union)
            if iou > best[0]:
                best = (iou, dx)
        metrics = {"silhouette_iou_front_visible_region": round(float(best[0]), 4),
                   "best_dx_px_at_1024": int(best[1]),
                   "visible_bottom_m": args.visible_bottom_m,
                   "note": "IoU over image-visible band only (source cropped at thighs); x-shift optimized."}
        print("metrics:", metrics)
        # compare sheet: source | render(front, cropped band) | overlay
        front = cv2.cvtColor(cv2.imread(str(out / f"{spec['name']}_front.png")), cv2.COLOR_BGR2RGB)
        fh = 900
        src_r = cv2.resize(src_crop, (int(fh * src_crop.shape[1] / src_crop.shape[0]), fh))
        fr_r = front[row_of(H) * fh // S: row_of(args.visible_bottom_m) * fh // S]
        # preserve aspect (front canvas is square; crop band is wider than source crop)
        fr_r = cv2.resize(fr_r, (int(fh * fr_r.shape[1] / fr_r.shape[0]), fh))
        overlay = src_r.copy()
        rm_small = cv2.resize((np.roll(rm, best[1], axis=1) * 255).astype(np.uint8),
                                (src_r.shape[1], fh), interpolation=cv2.INTER_NEAREST) > 0
        sm_small = cv2.resize((sm * 255).astype(np.uint8), (src_r.shape[1], fh), interpolation=cv2.INTER_NEAREST) > 0
        overlay[rm_small & sm_small] = (overlay[rm_small & sm_small] * 0.4 + np.array([60, 220, 60]) * 0.6).astype(np.uint8)
        overlay[rm_small & ~sm_small] = [230, 40, 40]
        overlay[sm_small & ~rm_small] = [40, 80, 230]
        sheet = np.hstack([src_r, fr_r, overlay])
        cv2.imwrite(str(out / f"{spec['name']}_compare.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"wrote {spec['name']}_compare.png  (green=match red=extra blue=missing)")

    (out / f"{spec['name']}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
