"""ISPRS Potsdam (2D semantic labelling benchmark) as a labelled, very-high-resolution R,G,B,NIR test set.

Source: ISPRS benchmark on urban semantic labelling, https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/
(38 true orthophoto tiles of 6000 x 6000 px at 5 cm over Potsdam, Germany; RGBIR = R, G, B, NIR, 8 bit; full reference
labels released for all tiles). Research use; cite the benchmark (see its terms of use).

Everything that decides a score is FIXED HERE, before any result was seen:

  * the official tile split (24 training / 14 test tiles, as used throughout the benchmark literature);
  * the label colours -> Potsdam class ids;
  * how our 12 FLAIR classes are merged into Potsdam's 4 scored classes (prediction side), and how Potsdam labels
    become FLAIR ids for few-shot fine-tuning (training side). Car and clutter are not scored (label 0 = ignore).
"""
import glob
import os
import re
from typing import Dict, List, Tuple

import numpy as np

POTSDAM_CLASSES = {1: "impervious surfaces", 2: "building", 3: "low vegetation", 4: "tree", 5: "car", 6: "clutter"}
SCORED = (1, 2, 3, 4)                       # car and clutter are not scored
COLOURS = {(255, 255, 255): 1, (0, 0, 255): 2, (0, 255, 255): 3, (0, 255, 0): 4, (255, 255, 0): 5, (255, 0, 0): 6}

TRAIN_TILES = ("2_10", "2_11", "2_12", "3_10", "3_11", "3_12", "4_10", "4_11", "4_12", "5_10", "5_11", "5_12",
               "6_7", "6_8", "6_9", "6_10", "6_11", "6_12", "7_7", "7_8", "7_9", "7_10", "7_11", "7_12")
TEST_TILES = ("2_13", "2_14", "3_13", "3_14", "4_13", "4_14", "4_15", "5_13", "5_14", "5_15", "6_13", "6_14",
              "6_15", "7_13")

# Prediction side: our FLAIR class (1-12) -> Potsdam scored class, 0 = "other" (always wrong on a scored pixel).
# 2 pervious surface (lawns, gardens, unsealed ground) -> low vegetation; 8 brushwood (woody) -> tree;
# 9 vineyard, 10 herbaceous, 11 agricultural -> low vegetation; 4 bare soil, 5 water, 12 plowed land -> other.
OURS_TO_POTSDAM = {1: 2, 2: 3, 3: 1, 4: 0, 5: 0, 6: 4, 7: 4, 8: 4, 9: 3, 10: 3, 11: 3, 12: 0}
# Training side (few-shot): Potsdam class -> FLAIR id used as the target. Trees -> deciduous (7), low vegetation ->
# herbaceous (10); car and clutter -> 0 (ignored, like unlabelled FLAIR pixels).
POTSDAM_TO_OURS = {1: 3, 2: 1, 3: 10, 4: 7, 5: 0, 6: 0}


def find_tile_files(root: str) -> Dict[str, Tuple[str, str]]:
    """{tile id: (RGBIR image path, full-reference label path)} found anywhere under `root`.
    Label files ending in _noBoundary (eroded borders) are not used."""
    imgs, labs = {}, {}
    for p in glob.glob(os.path.join(root, "**", "*.tif"), recursive=True):
        name = os.path.basename(p)
        m = re.search(r"potsdam_(\d+_\d+)_RGBIR\.tif$", name)
        if m:
            imgs[m.group(1)] = p
            continue
        m = re.search(r"potsdam_(\d+_\d+)_label\.tif$", name)
        if m:
            labs[m.group(1)] = p
    return {t: (imgs[t], labs[t]) for t in sorted(set(imgs) & set(labs))}


def decode_label(rgb: np.ndarray, tol: int = 0) -> Tuple[np.ndarray, float, float]:
    """(3, H, W) colour label -> ((H, W) uint8 Potsdam ids, unknown fraction, approximate fraction).

    Exact legend colours first. With tol > 0, a remaining pixel takes the NEAREST legend colour if every channel is
    within `tol` of it (one benchmark label file, top_potsdam_4_12_label.tif, is stored with noisy colours such as
    (9, 222, 221) for (0, 255, 255)); the share of such pixels is returned. Anything else stays 0 = unknown."""
    code = (rgb[0].astype(np.int32) << 16) | (rgb[1].astype(np.int32) << 8) | rgb[2].astype(np.int32)
    out = np.zeros(code.shape, dtype=np.uint8)
    for (r, g, b), k in COLOURS.items():
        out[code == ((r << 16) | (g << 8) | b)] = k
    approx = 0.0
    if tol > 0 and (out == 0).any():
        leg = np.array(list(COLOURS), dtype=np.int16)                               # (6, 3)
        vals = np.array(list(COLOURS.values()), dtype=np.uint8)
        flat, src = out.reshape(-1), rgb.reshape(3, -1)
        n_ok = 0
        all_idx = np.flatnonzero(flat == 0)
        for s in range(0, len(all_idx), 2_000_000):                                 # chunks: bounded memory
            idx = all_idx[s:s + 2_000_000]
            px = src[:, idx].astype(np.int16).T                                     # (n, 3)
            dist = np.abs(px[:, None, :] - leg[None]).max(-1)                       # (n, 6) max channel difference
            best = dist.argmin(1)
            ok = dist[np.arange(len(idx)), best] <= tol
            flat[idx[ok]] = vals[best[ok]]
            n_ok += int(ok.sum())
        approx = float(n_ok / out.size)
    return out, float((out == 0).mean()), approx


def downsample_image(x: np.ndarray, f: int) -> np.ndarray:
    """(C, H, W) uint8 -> block mean over f x f pixels (area resampling), uint8. H, W are cropped to multiples of f."""
    if f == 1:
        return x
    c, h, w = x.shape
    h, w = h - h % f, w - w % f
    y = x[:, :h, :w].reshape(c, h // f, f, w // f, f).astype(np.float32).mean((2, 4))
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def downsample_label(y: np.ndarray, f: int, n_classes: int = 7) -> np.ndarray:
    """(H, W) ids 0..n_classes-1 -> majority id per f x f block (ties -> the lower id)."""
    if f == 1:
        return y
    h, w = y.shape
    h, w = h - h % f, w - w % f
    blocks = y[:h, :w].reshape(h // f, f, w // f, f).transpose(0, 2, 1, 3).reshape(h // f, w // f, f * f)
    counts = np.stack([(blocks == k).sum(-1) for k in range(n_classes)], -1)
    return counts.argmax(-1).astype(np.uint8)


def tiles_of(h: int, w: int, size: int) -> List[Tuple[int, int]]:
    """Top-left corners of the non-overlapping size x size tiles that fit in (h, w)."""
    return [(r, c) for r in range(0, h - size + 1, size) for c in range(0, w - size + 1, size)]


def to_potsdam(pred_ours: np.ndarray) -> np.ndarray:
    """Our FLAIR class ids (1-12) -> Potsdam scored ids (1-4), 0 = other."""
    lut = np.zeros(13, dtype=np.uint8)
    for k, v in OURS_TO_POTSDAM.items():
        lut[k] = v
    return lut[pred_ours]


def to_ours(y_potsdam: np.ndarray) -> np.ndarray:
    """Potsdam ids (0-6) -> FLAIR ids used as few-shot targets (0 = ignored)."""
    lut = np.zeros(7, dtype=np.int64)
    for k, v in POTSDAM_TO_OURS.items():
        lut[k] = v
    return lut[y_potsdam]


def confusion(pred_ours: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """(4, 5) counts: rows = true scored class 1..4, columns = predicted class 1..4 then 'other'.
    Pixels whose truth is car, clutter or unknown are not counted."""
    p = to_potsdam(pred_ours).astype(np.int64)
    keep = (gt >= 1) & (gt <= 4)
    g = gt[keep].astype(np.int64) - 1
    pc = np.where(p[keep] == 0, 4, p[keep] - 1)
    return np.bincount(g * 5 + pc, minlength=20).reshape(4, 5)


def iou_per_class(conf: np.ndarray) -> np.ndarray:
    """IoU of the 4 scored classes from a (4, 5) confusion (NaN if a class is absent from truth and prediction)."""
    tp = np.diag(conf[:, :4]).astype(np.float64)
    denom = conf.sum(1) + conf[:, :4].sum(0) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def miou(conf: np.ndarray) -> float:
    return float(np.nanmean(iou_per_class(conf)))


def shot_order(n_candidates: int, rep: int) -> np.ndarray:
    """A fixed random order of the candidate shot tiles for repetition `rep`. The k shots are the first k, so the
    shots of k = 1 are part of those of k = 5, and so on, and every arm of one repetition gets the same shots."""
    return np.random.default_rng([rep, 424_242]).permutation(n_candidates)


def match_bands(x: np.ndarray, src: Dict, dst: Dict, bands: str) -> np.ndarray:
    """Linear per-band rescaling of a (C, H, W) uint8 image so that each chosen band has the mean and standard deviation
    of `dst` instead of `src` ({"mean": [4], "std": [4]}, e.g. from scripts/band_stats.py). bands: 'nir' (band 3 only)
    or 'all'. Label-free: the statistics come from images only. Returns uint8 (rounded, clipped to 0-255)."""
    idx = {"nir": [3], "all": list(range(x.shape[0]))}[bands]
    out = x.copy()
    for b in idx:
        if b >= x.shape[0]:
            continue
        v = (x[b].astype(np.float32) - src["mean"][b]) / max(src["std"][b], 1e-6) * dst["std"][b] + dst["mean"][b]
        out[b] = np.clip(np.round(v), 0, 255).astype(np.uint8)
    return out
