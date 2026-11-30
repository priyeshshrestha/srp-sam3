"""Score a trained run on ISPRS Potsdam (prepared by potsdam_prepare.py), without any training on Potsdam.

    python scripts/potsdam_eval.py --run ~/srp_phase3/outputs/long/train/runs/rgbi_s0 --data ~/potsdam_20cm \
        --out outputs/potsdam/zeroshot_20cm/rgbi_s0 [--tiles all|test] [--tile 500]

Each prepared Potsdam tile is cut into non-overlapping --tile x --tile pieces (500 px at 20 cm = 100 m, like a FLAIR
patch); all 12 class prompts are run per piece, the argmax is merged into Potsdam's classes
(datasets/potsdam.OURS_TO_POTSDAM, fixed before any result) and compared with the truth. Writes eval.npz (one 4x5
confusion per piece, with its tile id) and eval.json (mIoU over the 4 scored classes, per class, pixel accuracy).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from datasets.potsdam import (POTSDAM_CLASSES, SCORED, TEST_TILES, TRAIN_TILES, confusion, iou_per_class,  # noqa: E402
                              match_bands, miou, tiles_of)
from train.data import CHANNELS  # noqa: E402
from train.sam3_rgbi import normalise, predict_classes  # noqa: E402


def tile_list(which):
    return {"all": TRAIN_TILES + TEST_TILES, "test": TEST_TILES, "train": TRAIN_TILES}[which]


def summary(conf_sum):
    iou = iou_per_class(conf_sum)
    return {"miou": miou(conf_sum), "pixel_acc": float(np.trace(conf_sum[:, :4]) / max(1, conf_sum.sum())),
            "iou_per_class": {POTSDAM_CLASSES[c]: float(v) for c, v in zip(SCORED, iou)},
            "pred_other_frac": float(conf_sum[:, 4].sum() / max(1, conf_sum.sum())), "pixels": int(conf_sum.sum())}


def evaluate(net, channels, data_dir, tiles, size, device, log_every=50, match=None):
    """-> (confs (N, 4, 5) int64, tile ids (N,), corners (N, 2)).
    match: optional (src stats, dst stats, bands) -> every tile is band-matched first (datasets.potsdam.match_bands)."""
    confs, ids, corners = [], [], []
    amp = device == "cuda"
    t0 = time.time()
    with torch.inference_mode():
        for t in tiles:
            z = np.load(os.path.join(data_dir, f"{t}.npz"))
            x, y = z["x"], z["y"]
            if match:
                x = match_bands(x, *match)
            for r, c in tiles_of(*y.shape, size):
                xi = torch.from_numpy(np.ascontiguousarray(x[:CHANNELS[channels], r:r + size, c:c + size]))[None]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    pred = predict_classes(net, normalise(xi.to(device)), out_size=(size, size))
                confs.append(confusion(pred[0].cpu().numpy(), y[r:r + size, c:c + size]))
                ids.append(t)
                corners.append((r, c))
                if len(confs) % log_every == 0:
                    print(f"  {len(confs)} pieces  ({(time.time() - t0) / len(confs):.2f} s/piece)", flush=True)
    return np.array(confs, dtype=np.int64), np.array(ids), np.array(corners)


def save_eval(out, confs, ids, corners, meta):
    np.savez(os.path.join(out, "eval.npz"), conf=confs, tile=ids, corner=corners)
    res = dict(meta)
    res["all"] = summary(confs.sum(0))
    for split, tl in (("test", TEST_TILES), ("train", TRAIN_TILES)):
        m = np.isin(ids, tl)
        if m.any():
            res[split] = summary(confs[m].sum(0))
    with open(os.path.join(out, "eval.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    key = "test" if "test" in res else "all"
    print(f"  {out}: mIoU ({key} tiles) {res[key]['miou']:.4f}  per class "
          + ", ".join(f"{k} {v:.3f}" for k, v in res[key]["iou_per_class"].items()))
    return res


def main():
    from scripts.eval_sam3 import load_net
    from scripts.train_sam3 import pick_device
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="trained run directory (config.json + final.pt)")
    ap.add_argument("--data", required=True, help="output folder of potsdam_prepare.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", default="all", choices=["all", "test", "train"])
    ap.add_argument("--tile", type=int, default=500, help="piece size in pixels")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--match_src", help="band stats of the Potsdam images (scripts/band_stats.py --potsdam)")
    ap.add_argument("--match_dst", help="band stats of the FLAIR training images (scripts/band_stats.py --flair_root)")
    ap.add_argument("--match_bands", choices=["nir", "all"], help="rescale these bands from src to dst statistics")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "eval.json")):
        print(f"  {a.out}: already evaluated")
        return
    with open(os.path.join(a.run, "config.json")) as fh:
        cfg = json.load(fh)
    with open(os.path.join(a.data, "manifest.json")) as fh:
        man = json.load(fh)
    dev = pick_device(a.device)
    net = load_net(a.run, cfg["model"], cfg["channels"], cfg["lora_rank"], False, dev)
    match, match_meta = None, "none"
    if a.match_bands:
        if not (a.match_src and a.match_dst):
            sys.exit("--match_bands needs --match_src and --match_dst")
        match = (json.load(open(a.match_src)), json.load(open(a.match_dst)), a.match_bands)
        match_meta = a.match_bands
    confs, ids, corners = evaluate(net, cfg["channels"], a.data, tile_list(a.tiles), a.tile, dev, match=match)
    save_eval(a.out, confs, ids, corners, {"run": os.path.basename(os.path.normpath(a.run)), "channels": cfg["channels"],
                                           "seed": cfg["seed"], "resolution_cm": man["resolution_cm"], "tile_px": a.tile,
                                           "few_shot_k": 0, "is_measurement": cfg["model"] != "tiny",
                                           "band_match": match_meta,
                                           "band_match_stats": [match[0], match[1]] if match else None})


if __name__ == "__main__":
    main()
