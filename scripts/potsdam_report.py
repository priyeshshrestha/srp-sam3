"""Tables and a figure for the Potsdam zero-shot and few-shot runs.

    python scripts/potsdam_report.py --zeroshot outputs/potsdam/zeroshot_20cm outputs/potsdam/zeroshot_10cm \
        --fewshot outputs/potsdam/fewshot --out outputs/potsdam/report

--zeroshot: folders whose sub-folders hold eval.json/eval.npz from potsdam_eval.py (one per model, e.g. rgb_s0, rgbi_s0).
--fewshot: folder whose sub-folders hold potsdam_fewshot.py runs.
Scores are on the 14 official TEST tiles (zero-shot also on all 38). Confidence intervals: paired bootstrap that
resamples whole Potsdam tiles (the pieces of one tile are not independent).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from datasets.potsdam import POTSDAM_CLASSES, SCORED, TEST_TILES, iou_per_class, miou  # noqa: E402

ARM_NAME = {"rgb": "RGB", "rgbi": "RGB + NIR channel"}


def load(d):
    with open(os.path.join(d, "eval.json")) as fh:
        meta = json.load(fh)
    z = np.load(os.path.join(d, "eval.npz"))
    return meta, z["conf"], z["tile"].astype(str)


def per_tile(conf, tiles, keep):
    """(n_keep, 4, 5): confusions summed per Potsdam tile, in the order of `keep`."""
    return np.stack([conf[tiles == t].sum(0) for t in keep])


def boot_delta(ca, cb, n_boot=2000, seed=0):
    """mIoU(b) - mIoU(a) with a 95% CI; ca, cb: (T, 4, 5) per-tile confusions (same tiles)."""
    rng = np.random.default_rng(seed)
    t = len(ca)
    d = np.array([miou(cb[i].sum(0)) - miou(ca[i].sum(0)) for i in (rng.integers(0, t, t) for _ in range(n_boot))])
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"delta": miou(cb.sum(0)) - miou(ca.sum(0)), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


def tree_as(conf, names):
    """Where the true TREE pixels go: share predicted as each scored class (and 'other')."""
    row = conf[SCORED.index(4)].astype(np.float64)
    return dict(zip(names + ["other"], map(float, row / max(1.0, row.sum()))))


def fmt_ci(r):
    return f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]{' *' if r['significant'] else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zeroshot", nargs="*", default=[])
    ap.add_argument("--fewshot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines, res = ["# SAM 3 on ISPRS Potsdam (R, G, B, NIR; 4 scored classes)", ""], {"zeroshot": {}, "fewshot": {}}
    names = [POTSDAM_CLASSES[c] for c in SCORED]

    # ---------------- zero-shot
    zs, zsm = {}, {}
    for root in a.zeroshot:
        for d in sorted(glob.glob(os.path.join(root, "*", "eval.json"))):
            meta, conf, tiles = load(os.path.dirname(d))
            if meta.get("band_match", "none") == "none":
                zs[(meta["resolution_cm"], meta["channels"], meta["seed"])] = (meta, conf, tiles)
            else:                                                       # label-free band matching (separate table)
                zsm[(meta["resolution_cm"], meta["channels"], meta["seed"], meta["band_match"])] = (meta, conf, tiles)
    if zs:
        lines += ["## Zero-shot: FLAIR-trained models, no Potsdam training", "",
                  "| resolution | model | mIoU, 14 test tiles | mIoU, all 38 tiles | " + " | ".join(names)
                  + " | predicted 'other' |", "|---" * (5 + len(names)) + "|"]
        for (res_cm, ch, seed), (meta, conf, tiles) in sorted(zs.items()):
            m = np.isin(tiles, TEST_TILES)
            iou = iou_per_class(conf[m].sum(0))
            lines.append(f"| {res_cm} cm | {ARM_NAME.get(ch, ch)} (seed {seed}) | {miou(conf[m].sum(0)):.4f} | "
                         f"{miou(conf.sum(0)):.4f} | " + " | ".join(f"{v:.3f}" for v in iou)
                         + f" | {conf[m][..., 4].sum() / max(1, conf[m].sum()):.1%} |")
            res["zeroshot"][f"{res_cm}cm_{ch}_s{seed}"] = {"test": miou(conf[m].sum(0)), "all": miou(conf.sum(0)),
                                                           "iou_test": dict(zip(names, map(float, iou))),
                                                           "tree_pixels_as": tree_as(conf[m].sum(0), names)}
        lines += ["", "Paired RGB + NIR − RGB (same seed, same pieces; CI resamples whole tiles):", ""]
        for res_cm in sorted({k[0] for k in zs}):
            for seed in sorted({k[2] for k in zs if k[0] == res_cm}):
                if (res_cm, "rgb", seed) in zs and (res_cm, "rgbi", seed) in zs:
                    _, ca, ta = zs[(res_cm, "rgb", seed)]
                    _, cb, tb = zs[(res_cm, "rgbi", seed)]
                    if not np.array_equal(ta, tb):
                        sys.exit("ERROR: zero-shot runs scored on different pieces")
                    for split, keep in (("14 test tiles", list(TEST_TILES)), ("all 38 tiles", sorted(set(ta)))):
                        r = boot_delta(per_tile(ca, ta, keep), per_tile(cb, tb, keep))
                        lines.append(f"- {res_cm} cm, seed {seed}, {split}: {fmt_ci(r)}")
                        res["zeroshot"][f"delta_{res_cm}cm_s{seed}_{split.split()[0]}"] = r
        lines.append("")
    if zsm:
        lines += ["## Zero-shot with label-free band matching (Potsdam band statistics rescaled to FLAIR's)", "",
                  "| resolution | model | matched bands | mIoU, 14 test tiles | " + " | ".join(names)
                  + " | Δ vs same model unmatched | Δ vs RGB unmatched |", "|---" * (6 + len(names)) + "|"]
        res["zeroshot_matched"] = {}
        for (res_cm, ch, seed, mb), (meta, conf, tiles) in sorted(zsm.items()):
            m = np.isin(tiles, TEST_TILES)
            iou = iou_per_class(conf[m].sum(0))
            entry = {"test": miou(conf[m].sum(0)), "iou_test": dict(zip(names, map(float, iou)))}
            cells = []
            for ref_ch in (ch, "rgb"):
                ref = zs.get((res_cm, ref_ch, seed))
                if ref is None or not np.array_equal(ref[2], tiles):
                    cells.append("–")
                    continue
                r = boot_delta(per_tile(ref[1], ref[2], list(TEST_TILES)), per_tile(conf, tiles, list(TEST_TILES)))
                entry[f"delta_vs_{ref_ch}_unmatched"] = r
                cells.append(fmt_ci(r))
            lines.append(f"| {res_cm} cm | {ARM_NAME.get(ch, ch)} (seed {seed}) | {mb} | {entry['test']:.4f} | "
                         + " | ".join(f"{v:.3f}" for v in iou) + " | " + " | ".join(cells) + " |")
            res["zeroshot_matched"][f"{res_cm}cm_{ch}_s{seed}_{mb}"] = entry
        lines.append("")

    # ---------------- few-shot
    if a.fewshot:
        runs = {}
        for d in sorted(glob.glob(os.path.join(a.fewshot, "*", "eval.json"))):
            meta, conf, tiles = load(os.path.dirname(d))
            runs[(meta["init"], meta["few_shot_k"], meta["rep"])] = (meta, conf, tiles)
        if runs:
            inits = sorted({k[0] for k in runs})
            ks = sorted({k[1] for k in runs})
            lines += ["## Few-shot fine-tuning on k Potsdam pieces (100 m x 100 m each), scored on the 14 test tiles", "",
                      "| start model | k = 0 (zero-shot) | " + " | ".join(f"k = {k}" for k in ks) + " |",
                      "|---" * (2 + len(ks)) + "|"]
            for init in inits:
                row = []
                ch = next(v[0]["channels"] for k, v in runs.items() if k[0] == init)
                z0 = [v for (rc, c, s), v in zs.items() if rc == 20 and c == ch and f"_s{s}" in init]
                if z0 and not init.startswith("sam3_base"):
                    m = np.isin(z0[0][2], TEST_TILES)
                    row.append(f"{miou(z0[0][1][m].sum(0)):.4f}")
                else:
                    row.append("–")
                res["fewshot"][init] = {}
                for k in ks:
                    v = [miou(runs[(init, k, r)][1].sum(0)) for (i, kk, r) in runs if i == init and kk == k]
                    res["fewshot"][init][k] = v
                    row.append(f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} (n={len(v)})" if len(v) > 1
                               else (f"{v[0]:.4f} (n=1)" if v else "–"))
                lines.append(f"| {init} | " + " | ".join(row) + " |")
            # per-class IoU after few-shot (mean over repetitions)
            lines += ["", "Per-class IoU after few-shot fine-tuning (mean over repetitions):", "",
                      "| start model | k | " + " | ".join(names) + " |", "|---" * (2 + len(names)) + "|"]
            res["fewshot_iou"], res["fewshot_tree_as"] = {}, {}
            for init in inits:
                for k in ks:
                    v = [iou_per_class(runs[(i, kk, r)][1].sum(0)) for (i, kk, r) in runs if i == init and kk == k]
                    if v:
                        m_ = np.nanmean(v, 0)
                        lines.append(f"| {init} | {k} | " + " | ".join(f"{x:.3f}" for x in m_) + " |")
                        res["fewshot_iou"][f"{init}_k{k}"] = dict(zip(names, map(float, m_)))
                        res["fewshot_tree_as"][f"{init}_k{k}"] = {
                            c: float(np.mean([tree_as(runs[(i, kk, r)][1].sum(0), names)[c]
                                              for (i, kk, r) in runs if i == init and kk == k]))
                            for c in names + ["other"]}
            lines += ["", "True tree pixels predicted as low vegetation (share; zero-shot = k 0):", ""]
            for init in inits:
                ch = next(v[0]["channels"] for k, v in runs.items() if k[0] == init)
                z0 = [m for key, m in res["zeroshot"].items() if key == f"20cm_{init}" or
                      (key.startswith(f"20cm_{ch}_s") and key.endswith(init[-3:]) and not init.startswith("sam3_base"))]
                parts = ([f"k 0: {z0[0]['tree_pixels_as']['low vegetation']:.1%}"] if z0 else []) + \
                    [f"k {k}: {res['fewshot_tree_as'][f'{init}_k{k}']['low vegetation']:.1%}"
                     for k in ks if f"{init}_k{k}" in res["fewshot_tree_as"]]
                lines.append(f"- {init}: " + ", ".join(parts))

            def paired(i, j, title):
                """mIoU(j) - mIoU(i) per k, pooled over the repetitions both have (same shots), tiles resampled."""
                lines.extend(["", title, ""])
                for k in ks:
                    reps = sorted({r for (ii, kk, r) in runs if ii == i and kk == k} &
                                  {r for (jj, kk, r) in runs if jj == j and kk == k})
                    if not reps:
                        continue
                    ca = sum(per_tile(runs[(i, k, r)][1], runs[(i, k, r)][2], list(TEST_TILES)) for r in reps)
                    cb = sum(per_tile(runs[(j, k, r)][1], runs[(j, k, r)][2], list(TEST_TILES)) for r in reps)
                    r_ = boot_delta(ca, cb)
                    lines.append(f"- k = {k} ({len(reps)} repetitions): {fmt_ci(r_)}")
                    res["fewshot"][f"delta_{j}_minus_{i}_k{k}"] = r_

            # paired RGBI - RGB per k (same FLAIR seed)
            for i in inits:
                for j in inits:
                    if i.startswith("rgb_s") and j.startswith("rgbi_s") and i.split("_s")[-1] == j.split("_s")[-1]:
                        paired(i, j, "Paired RGB + NIR − RGB after few-shot fine-tuning (same shots; repetitions pooled):")
            # paired plain SAM 3 (no FLAIR training) - FLAIR-trained start, same channels
            for i in inits:
                for j in inits:
                    if j.startswith("sam3_base_") and i.startswith(j[len("sam3_base_"):] + "_s"):
                        paired(i, j, f"Paired plain SAM 3 − FLAIR-trained start ({j} − {i}; same shots, "
                                     "repetitions pooled):")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                cols = ["#257de0", "#f47230", "#00b894"]
                fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
                for n, init in enumerate(inits):
                    xs, ms = [], []
                    for k in ks:
                        v = res["fewshot"][init][k]
                        if v:
                            ax.scatter([k] * len(v), v, s=14, color=cols[n % 3], alpha=0.5)
                            xs.append(k)
                            ms.append(np.mean(v))
                    ax.plot(xs, ms, color=cols[n % 3], linewidth=2, marker="o", label=init)
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlabel("k = labelled Potsdam pieces used for fine-tuning")
                ax.set_ylabel("mIoU, 14 test tiles (4 classes)")
                ax.legend(frameon=False, fontsize=8)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                ax.grid(color="#e6e6e6", linewidth=0.8)
                fig.tight_layout()
                fig.savefig(os.path.join(a.out, "fewshot_curve.png"))
                plt.close(fig)
                lines += ["", "Figure: fewshot_curve.png"]
            except ImportError:
                pass
    with open(os.path.join(a.out, "potsdam_report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "potsdam_report.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
