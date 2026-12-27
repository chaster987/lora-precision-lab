"""Recompute MAE and valid-window luminance SSIM from the published PNGs."""

import math
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from .records import ROOT, check, load, read_study, rows


def metrics(rgb, other):
    if rgb.shape != other.shape or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 11:
        raise ValueError("need identically sized RGB arrays at least 11 by 11")

    def luminance(a):
        return (a[:, :, 0] * 0.299 + a[:, :, 1] * 0.587 + a[:, :, 2] * 0.114).astype(np.float64)

    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)[5:-5, 5:-5]

    rgb, other = rgb.astype(np.float32), other.astype(np.float32)
    x, y = luminance(rgb), luminance(other)
    mx, my = blur(x), blur(y)
    cov = blur(x * y) - mx * my
    vx = np.maximum(0, blur(x * x) - mx * mx)
    vy = np.maximum(0, blur(y * y) - my * my)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return {"mae": float(np.abs(rgb - other).mean(dtype=np.float64)), "ssim": float(ssim.mean())}


def read_image(case, arm):
    with Image.open(ROOT / "assets" / f"{case}_{arm}.png") as f:
        check(f.size == (1024, 768) and f.mode == "RGB", "unexpected render format")
        return np.asarray(f)


def verify_pair(a, b, target, name):
    measured = metrics(a, b)
    for key, value in measured.items():
        check(math.isclose(float(target[key]), value, abs_tol=1e-6), f"{name} {key} mismatch")
    return measured


def audit_pixels():
    cases, _, _, runs = read_study()
    boxes = load("boxes.json")
    regions = {(r["group"], r["object"]): r for r in rows("regions.csv") if r["arm"] == "adaptive"}
    results = {}
    for g in cases:
        left, right = read_image(g, "bf16"), read_image(g, "adaptive")
        results[g] = verify_pair(left, right, runs[g, "adaptive"], g)
        for key, (x, y, end_x, end_y) in boxes[g].items():
            check(0 <= x < end_x <= 1024 and 0 <= y < end_y <= 768, f"{g} {key} bounds")
            verify_pair(
                left[y:end_y, x:end_x], right[y:end_y, x:end_x], regions[g, key], f"{g} {key}"
            )
    return results


if __name__ == "__main__":
    result = audit_pixels()
    print("BF16 vs adaptive | raw RGB | six full images and 36 boxes verified")
    for name, item in result.items():
        print(f"{name:<14} MAE {item['mae']:.4f}   SSIM {item['ssim']:.5f}")
    print("Overall:", {k: round(mean(m[k] for m in result.values()), 5) for k in ("mae", "ssim")})
