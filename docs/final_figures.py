"""Figures for docs/final_results.md, computed from the report files (no typed-in numbers).

    python docs/final_figures.py --report outputs/cluster/final_report

Reads <report>/summary.json (train_report.py: 4 arms x 3 seeds, full test set) and
<report>/ign_comparison.json (compare_ign.py) and writes docs/fig/final_*.png.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SLOT = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3 (validated all-pairs, light mode)
CLASSES = ["building", "pervious surface", "impervious surface", "bare soil", "water", "coniferous", "deciduous",
           "brushwood", "vineyard", "herbaceous vegetation", "agricultural land", "plowed land"]
ARMS = [("rgb", "SAM 3, RGB"), ("rgb_ngrdi", "SAM 3, RGB + visible-index adapter (control)"),
        ("rgb_ndvi", "SAM 3, RGB + NDVI adapter"), ("rgbi", "SAM 3, RGB + NIR channel")]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def overview(s, g):
    rows = []
    for arm, name in ARMS:
        v = [s["runs"][f"{arm}_s{k}"]["miou"] for k in (0, 1, 2)]
        rows.append((name, v))
    rows += [("IGN Swin-B UPerNet, RGB", [g["models"]["IGN RGB"]["miou"]]),
             ("IGN Swin-B UPerNet, NIR-R-G", [g["models"]["IGN IRG"]["miou"]])]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    style(ax)
    for i, (name, v) in enumerate(rows):
        y = len(rows) - 1 - i
        ign = name.startswith("IGN")
        col = TEXT2 if ign else SLOT[0]
        if len(v) > 1:
            ax.plot([min(v), max(v)], [y, y], color=col, linewidth=2, solid_capstyle="round")
            ax.scatter(v, [y] * len(v), s=22, color="white", edgecolor=col, linewidth=1.5, zorder=3)
        m = float(np.mean(v))
        ax.scatter([m], [y], s=70, color=col, marker="D" if ign else "o", zorder=4, edgecolor="white", linewidth=1.5)
        lab = f"{m:.4f}" + ("  mean, 3 seeds" if len(v) > 1 else "  one model")
        ax.text(0.6415, y, lab, va="center", ha="left", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=9)
    ax.set_xlim(0.615, 0.6415)
    ax.set_xlabel("mIoU over 12 classes, 50,700 test images (higher is better)", color=TEXT, fontsize=9)
    ax.set_title("Overall result: every model on the same official test set", loc="left", color=TEXT, fontsize=10.5)
    fig.text(0.01, 0.01, "Open circles = the three seeds, filled = their mean. Diamonds = IGN's published models "
             "(one trained model each). The axis starts at 0.615 to show the differences.", color=TEXT2, fontsize=7.5)
    fig.subplots_adjust(left=0.36, right=0.80, top=0.88, bottom=0.22)
    fig.savefig(os.path.join(OUT, "final_overview.png"))
    plt.close(fig)


def deltas(s):
    rows = [("NIR as 4th channel  −  RGB", "delta_rgbi_minus_rgb"),
            ("NDVI adapter  −  RGB", "delta_rgbndvi_minus_rgb"),
            ("visible-index adapter (control)  −  RGB", "delta_rgbngrdi_minus_rgb"),
            ("NDVI adapter  −  visible-index adapter", "delta_rgbndvi_minus_rgbngrdi"),
            ("NDVI adapter  −  NIR as 4th channel", "delta_rgbndvi_minus_rgbi")]
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=200)
    style(ax)
    ax.axvline(0, color=TEXT2, linewidth=1)
    for i, (name, key) in enumerate(rows):
        y = len(rows) - 1 - i
        d = s[key]
        lo, hi = d["ci95"]
        col = SLOT[0] if d["significant"] else TEXT2
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.5, solid_capstyle="round")
        ax.scatter([d["delta"]], [y], s=60, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(0.0128, y, f"{d['delta']:+.4f}  [{lo:+.4f}, {hi:+.4f}]" + ("" if d["significant"] else "  n.s."),
                va="center", ha="left", color=TEXT, fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=9)
    ax.set_xlim(-0.004, 0.0128)
    ax.set_xticks([-0.004, 0, 0.004, 0.008, 0.012])
    ax.set_xlabel("paired difference in mIoU (dot) with 95% confidence interval (line)", color=TEXT, fontsize=9)
    ax.set_title("Paired comparisons: same seeds, same 50,700 test images", loc="left", color=TEXT, fontsize=10.5)
    fig.text(0.01, 0.01, "Blue = the interval excludes 0. Grey = not significant (n.s.). Intervals: bootstrap over "
             "test images, 3 seeds pooled.", color=TEXT2, fontsize=7.5)
    fig.subplots_adjust(left=0.36, right=0.72, top=0.88, bottom=0.25)
    fig.savefig(os.path.join(OUT, "final_deltas.png"))
    plt.close(fig)


def per_class(s):
    series = [("NIR as 4th channel − RGB", "delta_rgbi_minus_rgb"),
              ("NDVI adapter − RGB", "delta_rgbndvi_minus_rgb"),
              ("visible-index adapter (control) − RGB", "delta_rgbngrdi_minus_rgb")]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=200)
    style(ax)
    ax.axvline(0, color=TEXT2, linewidth=1)
    n = len(CLASSES)
    for j, (name, key) in enumerate(series):
        pc = s[key]["per_class"]
        for c in range(1, n + 1):
            y = (n - c) + (0.22 - 0.22 * j)
            d = pc[str(c)]
            ax.plot(d["ci95"], [y, y], color=SLOT[j], linewidth=2, solid_capstyle="round")
            ax.scatter([d["delta"]], [y], s=34, color=SLOT[j], zorder=3, edgecolor="white", linewidth=1.2,
                       label=name if c == 1 else None)
    for c in range(n - 1):
        ax.axhline(c + 0.5, color=GRID, linewidth=0.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(reversed(CLASSES)), fontsize=9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("paired difference in IoU against the RGB model (dot) with 95% confidence interval (line)",
                  color=TEXT, fontsize=9)
    ax.set_title("Where does it help? Change per class against RGB (3 seeds pooled)", loc="left", color=TEXT,
                 fontsize=10.5)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.94, bottom=0.09)
    fig.savefig(os.path.join(OUT, "final_per_class.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="outputs/cluster/final_report")
    a = ap.parse_args()
    s = json.load(open(os.path.join(a.report, "summary.json")))
    g = json.load(open(os.path.join(a.report, "ign_comparison.json")))
    os.makedirs(OUT, exist_ok=True)
    overview(s, g)
    deltas(s)
    per_class(s)
    print("wrote", ", ".join(f"docs/fig/final_{n}.png" for n in ("overview", "deltas", "per_class")))


if __name__ == "__main__":
    main()
