"""Shannon diversity as a biodiversity OUTPUT: how well does each model's map reproduce the habitat diversity of a patch?

    python scripts/shannon_check.py --model "RGB=$R/rgb_s0,$R/rgb_s1,$R/rgb_s2" --model "RGB+NIR=$R/rgbi_s0,..." \
        [--model "IGN NIR-R-G=$T/ign/irg"] --base RGB --out outputs/cluster/final_report/shannon

Every run directory holds eval.npz with one 12x12 confusion per test image (rows = truth, columns = prediction,
pixels of classes 1-12 only). Per image, the true class shares p (row sums) and the predicted shares q (column sums)
give H = -sum(s * ln s), the Shannon diversity index of the patch (0 = one class; ln 12 = 2.48 = all 12 equal).
Per model: mean true and predicted H, bias (predicted - true), mean absolute error, Pearson and Spearman r, and the
same at region level (shares summed over all images of a test domain). Several directories per model = seeds: the
per-image error is averaged over seeds. --base gives paired differences in MAE (bootstrap over test images).
No GPU, no images: only the saved confusions. Writes <out>.md and <out>.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from datasets.flair import domain_of  # noqa: E402

MIN_PX = 1000          # images with fewer labelled pixels (classes 1-12) are skipped


def shannon(counts: np.ndarray) -> np.ndarray:
    """(..., K) class pixel counts -> Shannon index H (natural log) of the class shares, per row."""
    counts = np.asarray(counts, dtype=np.float64)
    tot = counts.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(tot > 0, counts / tot, 0.0)
        h = -np.where(s > 0, s * np.log(s), 0.0).sum(-1)
    return h


def true_pred_h(conf: np.ndarray):
    """(N, K, K) per-image confusions -> (H_true, H_pred) per image."""
    return shannon(conf.sum(2)), shannon(conf.sum(1))


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def stats(h_true, h_pred):
    e = h_pred - h_true
    return {"mean_true": float(h_true.mean()), "mean_pred": float(h_pred.mean()), "bias": float(e.mean()),
            "mae": float(np.abs(e).mean()), "pearson": float(np.corrcoef(h_true, h_pred)[0, 1]),
            "spearman": float(np.corrcoef(rank(h_true), rank(h_pred))[0, 1])}


def paired_mae_delta(err_a, err_b, n_boot=1000, seed=0):
    """MAE(b) - MAE(a) with a 95% CI, resampling images (same resample for both). err_*: |H_pred - H_true| per image."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d[i] = err_b[idx].mean() - err_a[idx].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta": float(err_b.mean() - err_a.mean()), "ci95": [float(lo), float(hi)],
            "significant": bool(lo > 0 or hi < 0)}


def load_model(dirs):
    confs, rels = [], None
    for d in dirs:
        z = np.load(os.path.join(d, "eval.npz"), allow_pickle=False)
        r = [str(x) for x in z["rels"]]
        if rels is not None and r != rels:
            sys.exit(f"ERROR: {d} was evaluated on different test images")
        rels = r
        confs.append(z["conf"])
    return confs, rels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help='"name=dir[,dir,...]" (several dirs = seeds)')
    ap.add_argument("--base", help="model name the paired MAE differences are taken against")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()

    models, rels0 = {}, None
    for spec in a.model:
        name, dirs = spec.split("=", 1)
        confs, rels = load_model(dirs.split(","))
        if rels0 is not None and rels != rels0:
            sys.exit(f"ERROR: {name} was evaluated on different test images than the first model")
        rels0 = rels
        models[name] = confs
    truth = models[next(iter(models))][0].sum(2)
    for name, confs in models.items():
        for c in confs:
            if not np.array_equal(c.sum(2), truth):
                sys.exit(f"ERROR: {name}: the ground-truth pixel counts differ from the first model's")
    keep = truth.sum(1) >= MIN_PX
    h_true = shannon(truth)[keep]
    doms = np.array([domain_of(r) for r in rels0])[keep]

    res, err = {"n_images": int(keep.sum()), "min_px": MIN_PX, "models": {}, "pairs": {}}, {}
    for name, confs in models.items():
        per_seed = [stats(h_true, shannon(c.sum(1))[keep]) for c in confs]
        err[name] = np.mean([np.abs(shannon(c.sum(1))[keep] - h_true) for c in confs], 0)
        # region level: shares summed over all images of a domain
        reg = []
        for c in confs:
            ht, hp = [], []
            for dm in sorted(set(doms)):
                m = doms == dm
                ht.append(shannon(c[keep][m].sum(0).sum(1)))
                hp.append(shannon(c[keep][m].sum(0).sum(0)))
            reg.append(float(np.mean(np.abs(np.array(hp) - np.array(ht)))))
        agg = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
        agg["mae_sd_seeds"] = float(np.std([s["mae"] for s in per_seed], ddof=1)) if len(per_seed) > 1 else None
        agg["region_mae"] = float(np.mean(reg))
        agg["n_seeds"] = len(confs)
        res["models"][name] = agg
    if a.base:
        for name in models:
            if name != a.base:
                res["pairs"][f"{name} - {a.base}"] = paired_mae_delta(err[a.base], err[name], a.n_boot)

    lines = ["# Shannon diversity per test patch: predicted map vs ground truth", "",
             f"{res['n_images']:,} test images with >= {MIN_PX} labelled pixels (classes 1-12). H = Shannon index of the "
             "class shares in the patch (natural log; 0 = one class, 2.48 = all 12 equal). Seeds: metrics averaged over "
             "seeds. Region MAE: H of each test region's summed class shares.", "",
             "| Model | seeds | mean H true | mean H predicted | bias | MAE per image | Pearson r | Spearman r | "
             "MAE per region |", "|---|---|---|---|---|---|---|---|---|"]
    for name, s in res["models"].items():
        sd = f" ± {s['mae_sd_seeds']:.4f}" if s["mae_sd_seeds"] is not None else ""
        lines.append(f"| {name} | {s['n_seeds']} | {s['mean_true']:.3f} | {s['mean_pred']:.3f} | {s['bias']:+.3f} | "
                     f"{s['mae']:.4f}{sd} | {s['pearson']:.3f} | {s['spearman']:.3f} | {s['region_mae']:.4f} |")
    if res["pairs"]:
        lines += ["", "## Paired differences in MAE per image (negative = closer to the true diversity; 95% CI from a "
                  "bootstrap over test images; * = CI excludes 0)", "", "| Pair | Δ MAE | 95% CI |", "|---|---|---|"]
        for k, d in res["pairs"].items():
            lines.append(f"| {k} | {d['delta']:+.4f}{' *' if d['significant'] else ''} | "
                         f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] |")
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
