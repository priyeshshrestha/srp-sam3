"""Our fine-tuned SAM 3 runs next to IGN's published FLAIR-HUB models, paired on the same test images.

    T=outputs/fast/train
    python scripts/compare_ign.py --model "SAM3 RGB=$T/runs/rgb_s0" --model "SAM3 RGB+NIR=$T/runs/rgbi_s0" \
        --model "IGN RGB=$T/ign/rgb" --model "IGN NIR-R-G=$T/ign/irg" \
        --pair "IGN RGB:IGN NIR-R-G" --pair "IGN RGB:SAM3 RGB" --pair "IGN NIR-R-G:SAM3 RGB+NIR" \
        --priority 5 6 7 8 10 --out $T/ign/comparison

Every directory must hold an eval.npz (scripts/eval_sam3.py or scripts/eval_ign.py) for the SAME split and the
SAME test images in the same order; anything else is refused. --pair "A:B" reports mIoU(B) - mIoU(A) with a 95%
CI from the paired bootstrap over test images (train/metrics.paired_bootstrap_delta). Writes <out>.md and
<out>.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from datasets.flair import FLAIR_CLASSES  # noqa: E402
from train.metrics import iou_per_class, miou, miou_subset, paired_bootstrap_delta  # noqa: E402
from train.sam3_rgbi import CLASSES  # noqa: E402


def load(d):
    z = np.load(os.path.join(d, "eval.npz"), allow_pickle=False)
    meta = {}
    if os.path.exists(os.path.join(d, "eval.json")):
        with open(os.path.join(d, "eval.json")) as fh:
            meta = json.load(fh)
    return {"conf": z["conf"], "rels": [str(r) for r in z["rels"]], "sha": str(z["split_sha"]), "meta": meta}


def fmt_ci(r):
    return f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]" + (" *" if r["significant"] else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help='"name=directory with eval.npz"')
    ap.add_argument("--pair", action="append", default=[], help='"A:B" -> mIoU(B) - mIoU(A)')
    ap.add_argument("--priority", type=int, nargs="*", default=[])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()

    models = {}
    for spec in a.model:
        name, d = spec.split("=", 1)
        models[name.strip()] = load(d.strip())
    ref = next(iter(models.values()))
    for name, m in models.items():
        if m["sha"] != ref["sha"] or m["rels"] != ref["rels"]:
            sys.exit(f"ERROR: {name} was evaluated on a different split or different test images; not comparable")
    n_img = len(ref["rels"])

    lines = [f"# Fine-tuned SAM 3 vs IGN's published FLAIR-HUB models (paired, {n_img} test images)", "",
             f"Split sha `{ref['sha']}`; all models scored on the same images, FLAIR classes 1-12, confusion accumulated "
             "over all images. IGN models: Swin-Base + UPerNet trained by IGN on the 152,225 official training patches "
             "(models IGNF/FLAIR-HUB_LC-A_{RGB,IR}_swinbase-upernet, licence etalab-2.0), restricted to the same 12 "
             "classes as ours (argmax over the 12 matching outputs). NIR-R-G = IGN's 'IR' model: near-infrared replaces "
             "blue, so it is NOT RGB+NIR.", "",
             "| Model | mIoU, 12 classes | mIoU, priority classes | pixel accuracy | note |", "|---|---|---|---|---|"]
    res = {"n_images": n_img, "split_sha": ref["sha"], "models": {}, "pairs": {}}
    for name, m in models.items():
        tot = m["conf"].sum(0)
        pr = miou_subset(tot, a.priority) if a.priority else float("nan")
        note = ""
        if "outside_choice_frac" in m["meta"]:
            note = f"unrestricted argmax outside 1-12 on {100 * m['meta']['outside_choice_frac']:.2f}% of pixels"
        if m["meta"].get("seed") is not None:
            note = f"seed {m['meta']['seed']}"
        lines.append(f"| {name} | {miou(tot):.4f} | {pr:.4f} | {np.trace(tot) / tot.sum():.4f} | {note} |")
        res["models"][name] = {"miou": miou(tot), "miou_priority": pr, "pixel_acc": float(np.trace(tot) / tot.sum()),
                               "iou_per_class": {int(c): float(v) for c, v in zip(CLASSES, iou_per_class(tot))},
                               "meta": m["meta"]}

    if a.pair:
        lines += ["", "## Paired differences (B - A; 95% CI from a bootstrap over test images; * = CI excludes 0)", "",
                  "| A | B | Δ mIoU, 12 classes | Δ mIoU, priority classes |", "|---|---|---|---|"]
    for p in a.pair:
        an, bn = [s.strip() for s in p.split(":", 1)]
        r = paired_bootstrap_delta(models[an]["conf"], models[bn]["conf"], n_boot=a.n_boot,
                                   subset=a.priority or None)
        sub = fmt_ci(r["subset"]) if a.priority else "-"
        lines.append(f"| {an} | {bn} | {fmt_ci(r)} | {sub} |")
        res["pairs"][f"{bn} - {an}"] = r

    names = list(models)
    lines += ["", "## IoU per class", "", "| Class | " + " | ".join(names) + " | test pixels |",
              "|---|" + "---|" * (len(names) + 1)]
    for k, c in enumerate(CLASSES):
        cells = [f"{res['models'][n]['iou_per_class'][c]:.3f}" for n in names]
        star = " (priority)" if c in a.priority else ""
        lines.append(f"| {FLAIR_CLASSES[c]}{star} | " + " | ".join(cells) + f" | {int(ref['conf'].sum(0)[k].sum()):,} |")
    lines += ["", "_Read with care: IGN trained on 4x more patches with its own recipe (schedule, augmentation, "
                  "loss); our runs may be short (check steps and seeds in each run's config). The comparison is "
                  "model + training recipe, not architecture alone. The CI covers test-image sampling only, not training "
                  "randomness._"]
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
