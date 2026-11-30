"""NIR stress test: how much does each arm lose when the test images' NIR band is rescaled?

    python scripts/nir_stress_report.py \
        --arm rgbi=$L/rgbi_s0,$L/rgbi_s1,$L/rgbi_s2 --arm rgbi_nirjit=$N/rgbi_nirjit_s0,... \
        --stress rgbi@0.6=$S/rgbi_s0_x0.6,... --stress rgbi@1.6=... --stress rgbi_nirjit@0.6=... ... \
        --pair rgbi:rgbi_nirjit --out $S/report

--arm dirs are the runs' normal evaluations (nir_scale 1, usually the full test set); --stress dirs are
`eval_sam3.py --nir_scale X --limit N` evaluations of the same runs, in the same seed order. The normal confusions
are cut down to exactly the stress-test images, so every comparison is paired by image. Seeds are pooled by summing
per-image confusions. For each arm and scale: mIoU, and the drop (scaled - normal). For each pair A:B and scale:
B - A on the scaled images, and the robustness gain (drop of B) - (drop of A) = how much less B loses; 95% CIs by
resampling test images (the same resample for all four matrices). Writes <out>/nir_stress.md and nir_stress.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from train.metrics import miou  # noqa: E402


def load_eval(d):
    with open(os.path.join(d, "eval.json")) as fh:
        meta = json.load(fh)
    z = np.load(os.path.join(d, "eval.npz"), allow_pickle=False)
    return meta, z["conf"], [str(r) for r in z["rels"]]


def pooled(dirs, rels=None, want_scale=1.0):
    """Sum of per-image confusions over seeds (dirs), optionally restricted (and ordered) to `rels`."""
    total, seeds, out_rels = None, [], None
    for d in dirs:
        meta, conf, r = load_eval(d)
        if float(meta.get("nir_scale", 1.0)) != want_scale:
            sys.exit(f"ERROR: {d} has nir_scale {meta.get('nir_scale', 1.0)}, expected {want_scale}")
        if rels is not None:
            pos = {x: i for i, x in enumerate(r)}
            missing = [x for x in rels if x not in pos]
            if missing:
                sys.exit(f"ERROR: {d} lacks {len(missing)} of the stress-test images")
            conf, r = conf[[pos[x] for x in rels]], list(rels)
        if out_rels is not None and r != out_rels:
            sys.exit(f"ERROR: {d} was evaluated on different images than {dirs[0]}")
        out_rels = r
        total = conf.copy() if total is None else total + conf
        seeds.append(meta.get("seed"))
    return total, out_rels, seeds


def boot(fn, confs, n_boot, seed=0):
    """Point value of fn(*summed confs) and its 95% CI, resampling images (same indices for every matrix)."""
    n = confs[0].shape[0]
    point = fn(*[c.sum(0) for c in confs])
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = fn(*[c[idx].sum(0) for c in confs])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"delta": float(point), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=normal_eval_dir[,dir...] (seed order)")
    ap.add_argument("--stress", action="append", required=True, help="NAME@SCALE=stress_eval_dir[,dir...]")
    ap.add_argument("--pair", action="append", default=[], help="A:B -> B - A and (drop B) - (drop A)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    normal = {n: d.split(",") for n, d in (s.split("=", 1) for s in a.arm)}
    stress, rels0 = {}, None
    for spec in a.stress:
        key, dirs = spec.split("=", 1)
        name, scale = key.split("@")
        if name not in normal:
            sys.exit(f"ERROR: --stress {key} has no --arm {name}")
        conf, rels, seeds = pooled(dirs.split(","), want_scale=float(scale))
        if rels0 is not None and rels != rels0:
            sys.exit(f"ERROR: stress set {key} uses different test images than the first one")
        rels0 = rels
        stress[(name, float(scale))] = (conf, seeds)
    base = {}
    for name, dirs in normal.items():
        conf, _, seeds = pooled(dirs, rels=rels0)
        base[name] = (conf, seeds)
        for (n, sc), (_, s2) in stress.items():
            if n == name and s2 != seeds:
                sys.exit(f"ERROR: seeds of {name}@{sc} {s2} differ from the normal runs {seeds}")

    scales = sorted({sc for _, sc in stress})
    res = {"n_images": len(rels0), "scales": scales, "arms": {}, "pairs": {}}
    lines = ["# NIR stress test: test images with the NIR band rescaled", "",
             f"{len(rels0)} test images (fixed subset), seeds pooled. Drop = mIoU(scaled NIR) − mIoU(normal) on the "
             "same images; 95% CI by resampling images.", "",
             "| Arm | seeds | normal | " + " | ".join(f"NIR ×{sc:g}: mIoU (drop [CI])" for sc in scales) + " |",
             "|---|---|---|" + "---|" * len(scales)]
    for name, (bc, seeds) in base.items():
        row = [name, str(len(seeds)), f"{miou(bc.sum(0)):.4f}"]
        res["arms"][name] = {"seeds": seeds, "normal": miou(bc.sum(0))}
        for sc in scales:
            if (name, sc) not in stress:
                row.append("–")
                continue
            sc_conf = stress[(name, sc)][0]
            d = boot(lambda s, n: miou(s) - miou(n), [sc_conf, bc], a.n_boot)
            res["arms"][name][f"x{sc:g}"] = {"miou": miou(sc_conf.sum(0)), "drop": d}
            row.append(f"{miou(sc_conf.sum(0)):.4f} ({d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
                       f"{'*' if d['significant'] else ''})")
        lines.append("| " + " | ".join(row) + " |")
    for p in a.pair:
        A, B = p.split(":")
        lines += ["", f"## {B} vs {A}", "",
                  f"| NIR scale | {B} − {A} (scaled images) | robustness gain: drop({B}) − drop({A}) |", "|---|---|---|"]
        for sc in scales:
            if (A, sc) not in stress or (B, sc) not in stress:
                continue
            sa, sb, na, nb = stress[(A, sc)][0], stress[(B, sc)][0], base[A][0], base[B][0]
            d1 = boot(lambda a_, b_: miou(b_) - miou(a_), [sa, sb], a.n_boot)
            d2 = boot(lambda a_, b_, na_, nb_: (miou(b_) - miou(nb_)) - (miou(a_) - miou(na_)), [sa, sb, na, nb], a.n_boot)
            res["pairs"][f"{B} - {A} x{sc:g}"] = {"delta_scaled": d1, "robustness_gain": d2}
            f = lambda d: f"{d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]{' *' if d['significant'] else ''}"  # noqa: E731
            lines.append(f"| ×{sc:g} | {f(d1)} | {f(d2)} |")
    lines += ["", "_* 95% CI excludes 0. Positive robustness gain = the second arm loses less when NIR is rescaled._"]
    with open(os.path.join(a.out, "nir_stress.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "nir_stress.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
