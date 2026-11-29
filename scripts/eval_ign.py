"""Evaluate IGN's published FLAIR-HUB land-cover models (aerial imagery only) on OUR test images and OUR 12 classes.

    python scripts/eval_ign.py --model irg --root $FLAIR_DATA_DIR --split outputs/fast/train/split.json \
        --band_order rgb --limit 2000 --out outputs/fast/train/ign/irg
    python scripts/eval_ign.py --model rgb ...                         (same, the RGB twin)

Models (Hugging Face, public, licence etalab-2.0, attribution: IGN; FLAIR-HUB, arXiv 2506.07080), both
Swin-Base + UPerNet (segmentation_models_pytorch 0.4.0, the version IGN pins), trained by IGN on the 152,225
official FLAIR-HUB training patches with 19 COSIA outputs:
    irg  IGNF/FLAIR-HUB_LC-A_IR_swinbase-upernet    bands NIR, R, G   (blue dropped; NOT RGB+NIR)
    rgb  IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet   bands R, G, B
Bands and per-band normalisation are those of the models' own training configs (configs_train/config_modalities.yaml).

Prediction: argmax over the 12 outputs whose COSIA class maps to FLAIR classes 1-12, i.e. the same choice set as
our SAM 3 models (their 3 other trained classes, greenhouse / swimming pool / snow, and 4 untrained ones are
excluded). How often the unrestricted 19-way argmax would have picked a class outside 1-12 on evaluated pixels is
recorded as `outside_choice_frac`.

Weights are loaded STRICTLY: every model parameter must come from the checkpoint (IGN's own loader silently
re-initialises mismatching layers; that would quietly produce a broken model here). Only `criterion.*` (a loss
weight) and `model.fusion_handler.*` (unused with a single modality, see FusionHandler.forward case 1) are skipped.

Writes eval.npz / eval.json in the same format as scripts/eval_sam3.py, so the same paired statistics apply.
Resumable.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from datasets.flair_rgb import HUB_TO_FLAIR1  # noqa: E402
from train.metrics import K, confusion, summary  # noqa: E402
from train.sam3_rgbi import CLASSES  # noqa: E402

ARCH = "swin_base_patch4_window12_384"          # IGN config: swin_base_patch4_window12_384-upernet
N_OUT = 19                                      # COSIA outputs in the checkpoint (segmentation_head: 19 x 64)
IMG = 512
# bands: indices into OUR (R, G, B, NIR) tensor; IGN's configs give 1-based raster bands [4,1,2] / [1,2,3]
IGN_MODELS = {
    "irg": {"repo": "IGNF/FLAIR-HUB_LC-A_IR_swinbase-upernet", "bands": [3, 0, 1],
            "means": [106.59, 105.66, 111.35], "stds": [39.78, 52.23, 45.62]},
    "rgb": {"repo": "IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet", "bands": [0, 1, 2],
            "means": [105.66, 111.35, 102.18], "stds": [52.23, 45.62, 44.30]},
}
_FLAIR_TO_COSIA = {f: c for c, f in HUB_TO_FLAIR1.items()}
COSIA_FOR_FLAIR = [_FLAIR_TO_COSIA[c] for c in CLASSES]      # output channel of FLAIR class 1, 2, ..., 12
PREFIXES = {"model.encoders.AERIAL_RGBI.seg_model.": "encoder.",
            "model.main_decoders.AERIAL_LABEL-COSIA.seg_model.decoder.": "decoder.",
            "model.main_decoders.AERIAL_LABEL-COSIA.seg_model.segmentation_head.": "segmentation_head."}
SKIP = ("criterion.", "model.fusion_handler.")


def ign_input(x_uint8: torch.Tensor, spec: dict) -> torch.Tensor:
    """(B, 4, H, W) uint8-valued R, G, B, NIR -> (B, 3, H, W) float, the model's bands with its normalisation."""
    x = x_uint8[:, spec["bands"]].float()
    mean = torch.tensor(spec["means"], dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(spec["stds"], dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


def restricted_pred(logits: torch.Tensor) -> torch.Tensor:
    """(B, 19, H, W) COSIA logits -> (B, H, W) FLAIR ids 1..12, argmax over the 12 matching outputs only."""
    return logits[:, COSIA_FOR_FLAIR].argmax(1) + 1


def outside_choice(logits: torch.Tensor) -> torch.Tensor:
    """(B, H, W) bool: the unrestricted 19-way argmax is a class outside FLAIR 1..12."""
    lut = torch.tensor([1 <= HUB_TO_FLAIR1[i] <= K for i in range(N_OUT)], device=logits.device)
    return ~lut[logits.argmax(1)]


def remap_state_dict(sd: dict) -> dict:
    """IGN checkpoint keys -> keys of IgnSeg. Raises on any key that is neither mapped nor deliberately skipped."""
    out, unknown = {}, []
    for k, v in sd.items():
        if k.startswith(SKIP):
            continue
        for src, dst in PREFIXES.items():
            if k.startswith(src):
                out[dst + k[len(src):]] = v
                break
        else:
            unknown.append(k)
    if unknown:
        raise RuntimeError(f"unexpected checkpoint keys (different model layout?): {unknown[:5]}")
    return out


class IgnSeg(nn.Module):
    """IGN's single-modality path: encoder -> UPerNet decoder -> head -> bilinear to the input size
    (FLAIR_HUB_Model.forward with one mono modality: fusion is the identity).

    Built exactly as IGN builds it: the encoder from an smp model with in_channels=3, the decoder and head from a
    second smp model with in_channels=1 (FLAIR_Monotemp(..., channels=1, return_type='decoder')). The two differ
    only in the decoder's FPN stage for the raw input image (skip_conv 1 vs 3 channels), which UPerNetDecoder.forward
    never uses (it drops features[0]; 4 of the 5 fpn_stages run), so this matters only for strict loading."""

    def __init__(self):
        super().__init__()
        import segmentation_models_pytorch as smp

        def make(ch):
            return smp.create_model(arch="upernet", encoder_name="tu-" + ARCH, classes=N_OUT, in_channels=ch,
                                    img_size=IMG, encoder_weights=None)
        self.encoder = make(3).encoder
        dec = make(1)
        self.decoder, self.segmentation_head = dec.decoder, dec.segmentation_head

    def forward(self, x):
        out = self.segmentation_head(self.decoder(*self.encoder(x)))
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


def load_ign(name: str, weights: str = None) -> nn.Module:
    from safetensors.torch import load_file
    spec = IGN_MODELS[name]
    if weights is None:
        from huggingface_hub import hf_hub_download
        repo = spec["repo"]
        weights = hf_hub_download(repo, repo.split("/")[1] + ".safetensors")
    net = IgnSeg()
    sd = remap_state_dict(load_file(weights))
    own = net.state_dict()
    missing = sorted(set(own) - set(sd))
    wrong = [k for k in sd if k in own and tuple(sd[k].shape) != tuple(own[k].shape)]
    if missing or wrong:
        raise RuntimeError(f"{weights}: does not match the model: missing {missing[:5]}, wrong shape {wrong[:5]}")
    net.load_state_dict(sd, strict=True)
    return net


def main():
    from torch.utils.data import DataLoader
    from scripts.train_sam3 import pick_device
    from train.data import TestSet, load_split, test_subset

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(IGN_MODELS))
    ap.add_argument("--weights", help="local .safetensors (default: download from Hugging Face)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--band_order", required=True, choices=["rgb", "bgr"])
    ap.add_argument("--limit", type=int, default=0, help="the same fixed subset as the runs (TEST_LIMIT)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    split = load_split(a.split)
    rels = test_subset(split, a.limit)
    spec = IGN_MODELS[a.model]
    meta = {"split_sha": split["sha"], "n_test": len(rels), "limit": a.limit or None, "model": "ign_swinb_upernet",
            "channels": a.model, "seed": None, "ign_repo": spec["repo"], "bands_rgbi_idx": spec["bands"],
            "prediction": "argmax over the 12 outputs mapping to FLAIR 1-12", "is_measurement": True}

    final_npz, partial = os.path.join(a.out, "eval.npz"), os.path.join(a.out, "eval_partial.npz")
    if os.path.exists(final_npz):
        old = np.load(final_npz, allow_pickle=False)
        if str(old["split_sha"]) == split["sha"] and int(old["conf"].shape[0]) == len(rels):
            print(f"  {a.out}: evaluation already finished")
            return
        sys.exit(f"ERROR: {final_npz} is from a different split or test subset; delete it to re-evaluate")
    conf = np.zeros((len(rels), K, K), dtype=np.int64)
    done = np.zeros(len(rels), dtype=bool)
    outside = np.zeros(len(rels), dtype=np.int64)         # evaluated pixels where the 19-way argmax leaves 1..12
    if os.path.exists(partial):
        p = np.load(partial, allow_pickle=False)
        if str(p["split_sha"]) == split["sha"] and p["conf"].shape == conf.shape:
            conf, done, outside = p["conf"], p["done"], p["outside"]
            print(f"  resuming evaluation: {int(done.sum())}/{len(rels)} images already done")

    dev = pick_device(a.device)
    net = load_ign(a.model, a.weights).to(dev).eval()
    todo = [i for i in range(len(rels)) if not done[i]]
    ds = TestSet(a.root, rels, a.band_order, "rgbi")
    dl = DataLoader(torch.utils.data.Subset(ds, todo), batch_size=a.batch, num_workers=a.workers)
    t0, n, nb = time.time(), 0, 0

    def save(path):
        tmp = path + ".tmp.npz"
        np.savez(tmp, conf=conf, done=done, outside=outside, split_sha=split["sha"], rels=np.array(rels))
        os.replace(tmp, path)

    try:
        with torch.inference_mode():
            for x, y, idx in dl:
                logits = net(ign_input(x.to(dev), spec)).float()             # fp32 throughout: no autocast
                pred, out_c = restricted_pred(logits).cpu().numpy(), outside_choice(logits).cpu().numpy()
                for j, i in enumerate(idx.tolist()):
                    gt = y[j].numpy()
                    conf[i] = confusion(pred[j], gt)
                    outside[i] = int((out_c[j] & (gt >= 1) & (gt <= K)).sum())
                    done[i] = True
                n += len(idx)
                nb += 1
                if nb % max(1, a.save_every // a.batch) == 0:
                    save(partial)
                    print(f"  {int(done.sum())}/{len(rels)} images  ({(time.time() - t0) / n:.3f} s/image)", flush=True)
    except torch.cuda.OutOfMemoryError:
        save(partial)
        print("OUT OF GPU MEMORY during evaluation; progress saved; exit 3 = re-queue (or lower --batch)")
        sys.exit(3)
    if dev == "cuda":
        meta["peak_gb"] = torch.cuda.max_memory_reserved() / 1e9
    save(final_npz)
    if os.path.exists(partial):
        os.remove(partial)
    total = conf.sum(0)
    res = {**meta, **summary(total), "outside_choice_frac": float(outside.sum() / max(1, total.sum()))}
    with open(os.path.join(a.out, "eval.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"  {a.out}: mIoU {res['miou']:.4f}  pixel acc {res['pixel_acc']:.4f}  ({len(rels)} test images; "
          f"19-way argmax outside 1-12 on {100 * res['outside_choice_frac']:.2f}% of evaluated pixels)")


if __name__ == "__main__":
    main()
