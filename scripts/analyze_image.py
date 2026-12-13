#!/usr/bin/env python3
"""Analyze a character reference image -> spec.json ingredients.

Pipeline (no GPU, no model downloads):
  1. Foreground mask: alpha channel if present, else OpenCV GrabCut.
  2. Largest connected component + fill holes inside the bbox.
  3. Palette: k-means over masked pixels, globally and per vertical band.
  4. Silhouette profile: per-row left/right extents and width (normalized).

Output: analysis.json (mask stats, palette per band, silhouette rows)
        mask.png next to the input (for visual QA).
The agent (multimodal) then reads the image + this JSON and writes the
joint/skeleton spec (specs/*.json) consumed by build_character.py.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def foreground_mask(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb.shape[2] == 4 and img_rgb[:, :, 3].min() < 250:
        return (img_rgb[:, :, 3] > 20).astype(np.uint8)
    h, w = img_rgb.shape[:2]
    bgr = cv2.cvtColor(img_rgb[:, :, :3], cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (int(w * 0.04), int(h * 0.08), int(w * 0.92), int(h * 0.90))
    cv2.grabCut(bgr, mask, rect, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == 2) | (mask == 0), 0, 1).astype(np.uint8)


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = (lab == best).astype(np.uint8)
    # fill holes: flood background from border on inverted mask
    ff = (1 - out).astype(np.uint8) * 255
    h, w = out.shape
    flood = ff.copy()
    m = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, m, (0, 0), 128)
    holes = (flood == 255).astype(np.uint8)
    return np.clip(out + holes, 0, 1)


def kmeans_palette(px: np.ndarray, k: int) -> list:
    if len(px) == 0:
        return []
    px = px.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers = cv2.kmeans(px, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    order = np.argsort(-counts)
    return [
        {"rgb": [int(round(c)) for c in centers[i]],
         "share": round(float(counts[i] / max(1, counts.sum())), 3)}
        for i in order
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bands", type=int, default=8)
    args = ap.parse_args()

    path = Path(args.image)
    img = np.array(Image.open(path).convert("RGBA"))
    mask = largest_component(foreground_mask(img))
    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    h_img, w_img = mask.shape
    mask_crop = mask[y0:y1 + 1, x0:x1 + 1]

    Image.fromarray((mask * 255).astype(np.uint8)).save(path.with_name(path.stem + "_mask.png"))

    rgb = img[:, :, :3].reshape(-1, 3)
    fg_px = rgb[(mask > 0).ravel()]
    # subsample for kmeans speed
    if len(fg_px) > 60000:
        fg_px = fg_px[:: len(fg_px) // 60000 + 1]

    bh = (y1 - y0 + 1)
    bands = []
    for b in range(args.bands):
        by0 = y0 + bh * b // args.bands
        by1 = y0 + bh * (b + 1) // args.bands
        band_mask = mask[by0:by1] > 0
        px = img[by0:by1, :, :3][band_mask]
        if len(px) > 20000:
            px = px[:: len(px) // 20000 + 1]
        bands.append({
            "band": b,
            "v_top": round(b / args.bands, 3), "v_bottom": round((b + 1) / args.bands, 3),
            "palette": kmeans_palette(px, 4) if len(px) else [],
        })

    rows = []
    step = max(1, bh // 40)
    for r in range(y0, y1 + 1, step):
        row = np.where(mask[r] > 0)[0]
        if len(row):
            rows.append({
                "v": round((r - y0) / bh, 3),
                "left_u": round(float((row.min() - x0) / (x1 - x0)), 3),
                "right_u": round(float((row.max() - x0) / (x1 - x0)), 3),
                "width_u": round(float((row.max() - row.min()) / (x1 - x0)), 3),
                "fill": round(float(mask[r].sum() / max(1, row.max() - row.min() + 1)), 3),
            })

    analysis = {
        "image": str(path), "image_size": [w_img, h_img],
        "bbox_px": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
        "bbox_fraction": {
            "x0": round(x0 / w_img, 4), "y0": round(y0 / h_img, 4),
            "x1": round(x1 / w_img, 4), "y1": round(y1 / h_img, 4)},
        "aspect_w_h": round((x1 - x0) / max(1, (y1 - y0)), 3),
        "palette_global": kmeans_palette(fg_px, 8),
        "bands": bands,
        "silhouette_rows": rows,
        "cropped_at_bottom": bool(y1 >= h_img - 3),
        "cropped_at_top": bool(y0 <= 3),
    }
    out = Path(args.out) if args.out else path.with_name(path.stem + "_analysis.json")
    out.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"bbox px x[{x0}..{x1}] y[{y0}..{y1}] aspect={analysis['aspect_w_h']}")
    print(f"cropped bottom={analysis['cropped_at_bottom']} top={analysis['cropped_at_top']}")
    print("palette:", analysis["palette_global"][:5])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
