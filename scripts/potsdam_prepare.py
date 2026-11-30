"""Prepare ISPRS Potsdam for our models: resample to a FLAIR-like resolution, check bands and labels.

    python scripts/potsdam_prepare.py --raw ~/potsdam_raw --factor 4 --out ~/potsdam_20cm   # 5 cm -> 20 cm
    python scripts/potsdam_prepare.py --raw ~/potsdam_raw --factor 2 --out ~/potsdam_10cm   # 5 cm -> 10 cm

--raw: any folder containing (possibly in subfolders) top_potsdam_<a>_<b>_RGBIR.tif and the full-reference
top_potsdam_<a>_<b>_label.tif files. Per tile it writes <out>/<tile>.npz (x: (4, H, W) uint8 R,G,B,NIR; y: (H, W)
uint8 Potsdam ids) and <out>/manifest.json (split, sizes, checks), plus <out>/preview_<tile>.png for one tile.

Checks (stops rather than guessing):
  * all 38 benchmark tiles present (24 train + 14 test), 4 bands each;
  * label colours: exact legend colours, else the nearest one if every channel is within 64 (one benchmark file,
    4_12, has noisy colours; the share is recorded); at most 1% of pixels may remain unknown;
  * channel 3 is NIR: trees must have a clearly higher NDVI than impervious surfaces (vegetation reflects NIR).
The per-class band means are written to the manifest for a human look (R vs B cannot be told apart this way).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from datasets.flair import _read_tif  # noqa: E402
from datasets.potsdam import (POTSDAM_CLASSES, TEST_TILES, TRAIN_TILES, decode_label, downsample_image,  # noqa: E402
                              downsample_label, find_tile_files)

MAX_UNKNOWN = 0.01
COLOUR_TOL = 64          # nearest legend colour if every channel is within this (one benchmark file is noisy)
MIN_NDVI_GAP = 0.15


def class_band_means(x, y):
    return {POTSDAM_CLASSES[k]: [float(x[b][y == k].mean()) for b in range(4)] for k in range(1, 7) if (y == k).any()}


def ndvi_mean(x, mask):
    r, n = x[0][mask].astype(np.float64), x[3][mask].astype(np.float64)
    return float(np.mean((n - r) / (n + r + 1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--factor", type=int, required=True, help="downsampling factor from 5 cm (4 -> 20 cm)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = find_tile_files(a.raw)
    missing = sorted(set(TRAIN_TILES + TEST_TILES) - set(files))
    if missing:
        sys.exit(f"ERROR: {len(missing)} benchmark tiles not found under {a.raw}: {missing}. Need the RGBIR orthophotos "
                 "and the full reference labels (top_potsdam_<a>_<b>_label.tif).")
    os.makedirs(a.out, exist_ok=True)
    man = {"factor": a.factor, "resolution_cm": 5 * a.factor, "tiles": {}}
    for t in TRAIN_TILES + TEST_TILES:
        img_p, lab_p = files[t]
        x = _read_tif(img_p)
        if x.shape[0] != 4:
            sys.exit(f"ERROR: {img_p} has {x.shape[0]} bands, expected 4 (R, G, B, NIR)")
        x = x.astype(np.uint8) if x.dtype == np.uint8 else np.clip(x, 0, 255).astype(np.uint8)
        lab = _read_tif(lab_p)[:3]
        y, unknown, approx = decode_label(lab, tol=COLOUR_TOL)
        if unknown > MAX_UNKNOWN:
            sys.exit(f"ERROR: {lab_p}: {unknown:.1%} of pixels have colours outside the legend")
        if x.shape[1:] != y.shape:
            sys.exit(f"ERROR: tile {t}: image {x.shape[1:]} and label {y.shape} differ in size")
        means = class_band_means(x, y)
        gap = None
        if (y == 4).sum() >= 100 and (y == 1).sum() >= 100:
            gap = ndvi_mean(x, y == 4) - ndvi_mean(x, y == 1)
            if gap < MIN_NDVI_GAP:
                sys.exit(f"ERROR: tile {t}: NDVI(tree) - NDVI(impervious) = {gap:.2f} < {MIN_NDVI_GAP}: channel 3 does "
                         "not look like NIR. Check the band order before using this data.")
        xs, ys = downsample_image(x, a.factor), downsample_label(y, a.factor)
        np.savez_compressed(os.path.join(a.out, f"{t}.npz"), x=xs, y=ys)
        man["tiles"][t] = {"split": "train" if t in TRAIN_TILES else "test", "shape": list(ys.shape),
                           "unknown_colour_frac": unknown, "nearest_colour_frac": approx, "ndvi_gap_tree_minus_impervious": gap,
                           "class_frac": {POTSDAM_CLASSES[k]: float((ys == k).mean()) for k in range(1, 7)},
                           "band_means_R_G_B_NIR": means}
        print(f"  {t}: {ys.shape}  unknown colours {unknown:.3%}  nearest-colour {approx:.1%}  NDVI gap {gap if gap is None else round(gap, 2)}",
              flush=True)
        if t == TEST_TILES[0]:
            try:
                from PIL import Image
                Image.fromarray(np.transpose(xs[:3], (1, 2, 0))).save(os.path.join(a.out, f"preview_{t}_rgb.png"))
                Image.fromarray(np.transpose(xs[[3, 0, 1]], (1, 2, 0))).save(os.path.join(a.out, f"preview_{t}_nir-r-g.png"))
            except ImportError:
                pass
    if not any(v["ndvi_gap_tree_minus_impervious"] is not None for v in man["tiles"].values()):
        sys.exit("ERROR: no tile had enough tree and impervious pixels to check that channel 3 is NIR")
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    print(f"wrote {len(man['tiles'])} tiles to {a.out} (resolution {5 * a.factor} cm)")


if __name__ == "__main__":
    main()
