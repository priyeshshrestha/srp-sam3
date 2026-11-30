"""Per-band mean and standard deviation (R, G, B, NIR) of an image collection, for label-free band matching.

    # FLAIR training images: a fixed random sample (seed 0) of the training patches of a split
    python scripts/band_stats.py --flair_root $FLAIR_DATA_DIR --split $T/split.json --band_order rgb --n 1000 --out flair_bands.json
    # Potsdam: the images of the official TRAINING tiles only (prepared by potsdam_prepare.py); labels are not read
    python scripts/band_stats.py --potsdam ~/potsdam_20cm --tiles train --out potsdam_bands.json

Pixels are pooled over all images (sums in float64). Used by potsdam_eval.py --match_src/--match_dst.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402


def accumulate(images):
    s = s2 = None
    n = 0
    for x in images:
        x = x.reshape(x.shape[0], -1).astype(np.float64)
        s = x.sum(1) if s is None else s + x.sum(1)
        s2 = (x ** 2).sum(1) if s2 is None else s2 + (x ** 2).sum(1)
        n += x.shape[1]
    mean = s / n
    return {"mean": mean.tolist(), "std": np.sqrt(np.maximum(s2 / n - mean ** 2, 0)).tolist(), "n_pixels": int(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flair_root")
    ap.add_argument("--split")
    ap.add_argument("--band_order")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--potsdam")
    ap.add_argument("--tiles", default="train", choices=["train", "test", "all"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.potsdam:
        from datasets.potsdam import TEST_TILES, TRAIN_TILES
        tl = {"train": TRAIN_TILES, "test": TEST_TILES, "all": TRAIN_TILES + TEST_TILES}[a.tiles]
        res = accumulate(np.load(os.path.join(a.potsdam, f"{t}.npz"))["x"] for t in tl)
        res["source"] = {"potsdam": os.path.basename(os.path.normpath(a.potsdam)), "tiles": a.tiles, "n_images": len(tl)}
    elif a.flair_root and a.split and a.band_order:
        from train.data import load_rgbi, load_split
        train = sorted(load_split(a.split)["train"])
        pick = [train[i] for i in np.sort(np.random.default_rng(0).permutation(len(train))[:a.n])]
        res = accumulate(load_rgbi(a.flair_root, rel, a.band_order)[0] for rel in pick)
        res["source"] = {"flair_split_sha": load_split(a.split)["sha"], "n_images": len(pick), "sample_seed": 0}
    else:
        sys.exit("give --potsdam DIR, or --flair_root, --split and --band_order")
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(a.out, "mean", np.round(res["mean"], 1), "std", np.round(res["std"], 1))


if __name__ == "__main__":
    main()
