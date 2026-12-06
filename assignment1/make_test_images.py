"""Generate two synthetic grayscale test images for HistMatch.py.

source.png - a dark, low-contrast scene (levels squeezed into roughly 20..100)
target.png - a different, bright, high-contrast scene (wide histogram)
"""
import os
import sys

import cv2
import numpy as np


def scene(h, w, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = 0.5 * x / w + 0.3 * y / h                      # smooth gradient
    for _ in range(6):                                   # soft blobs
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(0.08, 0.2) * min(h, w)
        amp = rng.uniform(-0.6, 0.6)
        img += amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * r * r))
    img[h // 8: 3 * h // 8, w // 10: w // 3] += 0.5      # a bright rectangle
    img += 0.15 * np.sin(x / 9.0) * (y > 0.6 * h)         # stripes at the bottom
    img += rng.normal(0, 0.03, img.shape)                # noise
    return (img - img.min()) / (img.max() - img.min())


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    src = 20 + 80 * scene(256, 320, seed=1) ** 1.5           # dark, narrow range
    tgt = 255 * np.clip(scene(256, 320, seed=7) ** 0.6, 0, 1)  # bright, wide
    cv2.imwrite(os.path.join(out_dir, "source.png"), np.round(src).astype(np.uint8))
    cv2.imwrite(os.path.join(out_dir, "target.png"), np.round(tgt).astype(np.uint8))
    print(f"wrote source.png and target.png to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "images"))
