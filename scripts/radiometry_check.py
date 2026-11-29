"""Do the flight campaigns (domains) differ radiometrically, and does that relate to how well the models do there?

    python scripts/radiometry_check.py --split $T/split.json --root $FLAIR_DATA_DIR --band_order rgb \
        --out $T/radiometry [--dates $T/season/patch_dates.json] [--runs $T/runs/rgb_s0 $T/runs/rgbi_s0]

For every domain, up to --per_domain patches are sampled (seeded). In each patch, for each class in --classes with at
least --min_px pixels, the mean 8-bit value of R, G, B and NIR over that class's pixels is taken. Per class and band:

  between-domain sd   spread of the per-domain means
  within-domain sd    typical spread of patch means INSIDE one domain (root of the mean within-domain variance)
  ratio               between / within. Well above 1 = the domains differ more than patches of one domain do,
                      i.e. a campaign effect (stretch, camera, date, region; this script cannot separate them).
                      Impervious surface (roads) changes little with season, so a large ratio there points to
                      radiometry rather than vegetation phenology.

With --runs (finished runs evaluated on the same test images), each TEST domain gets a radiometric distance: the
Euclidean distance of its class-mean colours from the mean of the TRAIN domains, in units of the between-domain sd
(averaged over the classes it has), and Pearson r of that distance with the per-domain mIoU of each run and with the
per-domain difference of the last two runs. Descriptive (16 test domains): nothing here is a test of a cause.
Writes <out>/radiometry.md and radiometry.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from datasets.flair import FLAIR_CLASSES, domain_of  # noqa: E402

BANDS = ("R", "G", "B", "NIR")


def class_band_means(x, y, classes, min_px):
    """(4, H, W) uint8 and (H, W) labels -> {class: [mean R, G, B, NIR]} for classes with >= min_px pixels."""
    out = {}
    for c in classes:
        m = y == c
        if m.sum() >= min_px:
            out[c] = [float(x[b][m].mean()) for b in range(4)]
    return out


def summarise(per_patch):
    """per_patch: {domain: [ {class: [4 means]} per patch ]} ->
    {class: {"domains": {dom: {"mean": [4], "n": k}}, "between_sd": [4], "within_sd": [4], "ratio": [4]}}"""
    classes = sorted({c for pts in per_patch.values() for p in pts for c in p})
    out = {}
    for c in classes:
        doms, within_var = {}, []
        for dom, pts in per_patch.items():
            v = np.array([p[c] for p in pts if c in p])
            if len(v):
                doms[dom] = {"mean": v.mean(0).tolist(), "n": int(len(v))}
                if len(v) >= 2:
                    within_var.append(v.var(0, ddof=1))
        if len(doms) < 2:
            continue
        means = np.array([d["mean"] for d in doms.values()])
        between = means.std(0, ddof=1)
        within = np.sqrt(np.mean(within_var, 0)) if within_var else np.full(4, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = between / within
        out[c] = {"domains": doms, "between_sd": between.tolist(), "within_sd": within.tolist(), "ratio": ratio.tolist()}
    return out


def radiometric_distance(summary, train_doms, dom):
    """Mean over classes of || (dom mean - train-domain mean) / between-domain sd ||; None if no class to compare."""
    ds = []
    for c, s in summary.items():
        tr = [s["domains"][d]["mean"] for d in train_doms if d in s["domains"]]
        if dom not in s["domains"] or not tr:
            continue
        sd = np.array(s["between_sd"])
        sd[sd == 0] = 1.0
        ds.append(float(np.linalg.norm((np.array(s["domains"][dom]["mean"]) - np.mean(tr, 0)) / sd)))
    return float(np.mean(ds)) if ds else None


def per_domain_miou(run_dir):
    from train.metrics import miou
    z = np.load(os.path.join(run_dir, "eval.npz"), allow_pickle=False)
    by = {}
    for conf, rel in zip(z["conf"], z["rels"]):
        by.setdefault(domain_of(str(rel)), []).append(conf)
    return {d: miou(np.sum(c, 0)) for d, c in by.items()}, [str(r) for r in z["rels"]]


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    from train.data import load_rgbi, load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--band_order", required=True, choices=["rgb", "bgr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", type=int, nargs="+", default=[3, 6, 7, 10],
                    help="FLAIR ids (default impervious, coniferous, deciduous, herbaceous)")
    ap.add_argument("--per_domain", type=int, default=30)
    ap.add_argument("--min_px", type=int, default=2000)
    ap.add_argument("--dates", help="patch_dates.json from season_check.py (adds the median date per domain)")
    ap.add_argument("--runs", nargs="*", default=[], help="evaluated runs; the last two give the per-domain difference")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    split = load_split(a.split)
    role = {r: "test" for r in split["test"]}
    role.update({r: "train" for r in split["train"]})
    by_dom = {}
    for r in sorted(role):
        by_dom.setdefault(domain_of(r), []).append(r)
    dom_role = {d: role[rs[0]] for d, rs in by_dom.items()}
    dates = {}
    if a.dates and os.path.exists(a.dates):
        with open(a.dates) as fh:
            dates = json.load(fh)

    rng = np.random.default_rng(0)
    per_patch, med_date = {}, {}
    for dom, rels in sorted(by_dom.items()):
        pick = rels if len(rels) <= a.per_domain else [rels[i] for i in sorted(rng.permutation(len(rels))[:a.per_domain])]
        per_patch[dom] = [class_band_means(*load_rgbi(a.root, r, a.band_order), a.classes, a.min_px) for r in pick]
        ds = sorted(dates[r] for r in rels if r in dates)
        med_date[dom] = ds[len(ds) // 2] if ds else ""
        print(f"  {dom}: {len(pick)} patches read", flush=True)
    summ = summarise(per_patch)

    lines = ["# Radiometry per domain (8-bit values, mean over the pixels of one class)", "",
             f"Up to {a.per_domain} patches per domain; a class counts in a patch with >= {a.min_px} pixels. "
             "Ratio = between-domain sd / within-domain sd. Well above 1: domains differ more than patches of one "
             "domain do (campaign effect: stretch, camera, date or region; not separable here).", "",
             "| Class | domains | between-domain sd R / G / B / NIR | within-domain sd R / G / B / NIR | ratio R / G / B / NIR |",
             "|---|---|---|---|---|"]
    f3 = lambda v: " / ".join(f"{x:.1f}" for x in v)
    for c, s in summ.items():
        lines.append(f"| {FLAIR_CLASSES[c]} | {len(s['domains'])} | {f3(s['between_sd'])} | {f3(s['within_sd'])} | "
                     f"{f3(s['ratio'])} |")
    for c, s in summ.items():
        lines += ["", f"### {FLAIR_CLASSES[c]}: mean value per domain", "",
                  "| Domain | train/test | median date | patches | R | G | B | NIR |", "|---|---|---|---|---|---|---|---|"]
        for dom, d in sorted(s["domains"].items()):
            lines.append(f"| {dom} | {dom_role[dom]} | {med_date.get(dom, '')} | {d['n']} | "
                         + " | ".join(f"{v:.1f}" for v in d["mean"]) + " |")

    res = {"classes": a.classes, "per_domain": a.per_domain, "summary": {int(c): s for c, s in summ.items()},
           "median_date": med_date, "role": dom_role}
    if a.runs:
        train_doms = [d for d, r in dom_role.items() if r == "train"]
        mious, rels0 = {}, None
        for run in a.runs:
            m, rels = per_domain_miou(run)
            if rels0 is not None and rels != rels0:
                sys.exit(f"ERROR: {run} was evaluated on different test images than {a.runs[0]}")
            rels0 = rels
            mious[os.path.basename(os.path.normpath(run))] = m
        names = list(mious)
        test_doms = sorted(d for d in mious[names[0]] if radiometric_distance(summ, train_doms, d) is not None)
        dist = {d: radiometric_distance(summ, train_doms, d) for d in test_doms}
        hdr = " | ".join(f"mIoU {n}" for n in names)
        diff_name = f"{names[-1]} - {names[-2]}" if len(names) >= 2 else None
        lines += ["", "## Test domains: radiometric distance from the training domains vs results", "",
                  "Distance = mean over classes of the colour difference from the average train domain, in units of the "
                  "between-domain sd. Descriptive only.", "",
                  f"| Domain | median date | distance | {hdr} |" + (f" Δ {diff_name} |" if diff_name else ""),
                  "|---|---|---|" + "---|" * len(names) + ("---|" if diff_name else "")]
        for d in sorted(test_doms, key=lambda d: dist[d]):
            cells = " | ".join(f"{mious[n][d]:.3f}" for n in names)
            delta = f" {mious[names[-1]][d] - mious[names[-2]][d]:+.3f} |" if diff_name else ""
            lines.append(f"| {d} | {med_date.get(d, '')} | {dist[d]:.2f} | {cells} |{delta}")
        corr = {f"mIoU {n}": pearson([dist[d] for d in test_doms], [mious[n][d] for d in test_doms]) for n in names}
        if diff_name:
            corr[f"Δ {diff_name}"] = pearson([dist[d] for d in test_doms],
                                             [mious[names[-1]][d] - mious[names[-2]][d] for d in test_doms])
        lines += ["", f"Pearson r with the distance over {len(test_doms)} test domains: "
                  + ", ".join(f"{k}: {v:+.2f}" for k, v in corr.items()) + ".",
                  "", "_With ~16 domains, |r| below about 0.5 is compatible with no relation (p > 0.05)._"]
        res.update({"distance": dist, "per_domain_miou": mious, "pearson_r": corr})
    with open(os.path.join(a.out, "radiometry.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "radiometry.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
