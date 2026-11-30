"""Figure for the Potsdam section of docs/complete_report.md, computed from the report file (no typed-in numbers).

    python docs/potsdam_figures.py --report outputs/cluster/potsdam

Reads <report>/potsdam_report.json (scripts/potsdam_report.py) and writes docs/fig/potsdam_fewshot.png:
(a) mIoU over the 4 scored classes against the number of labelled Potsdam pieces k (k = 0 = zero-shot),
(b) tree IoU, the class that changes most.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SLOT = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3 (same as docs/final_figures.py)
STARTS = [("rgb_s0", "rgb", "FLAIR-trained, RGB"), ("rgbi_s0", "rgbi", "FLAIR-trained, RGB + NIR"),
          ("sam3_base_rgbi", None, "plain SAM 3, RGB + NIR")]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    r = json.load(open(os.path.join(a.report, "potsdam_report.json")))
    ks = sorted({int(k) for init, _, _ in STARTS for k in r["fewshot"].get(init, {}) if r["fewshot"][init][k]})
    xs = [0] + ks
    pos = {k: i for i, k in enumerate(xs)}                     # evenly spaced: 0, 1, 5, 20
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
    for n, (init, ch, name) in enumerate(STARTS):
        col = SLOT[n]
        z0 = r["zeroshot"].get(f"20cm_{ch}_s0") if ch else None
        # (a) mIoU: single repetitions as small open dots, mean as line
        px, py = ([0], [z0["test"]]) if z0 else ([], [])
        for k in ks:
            v = r["fewshot"][init].get(str(k), [])
            if v:
                jit = (n - 1) * 0.06
                axes[0].scatter([pos[k] + jit] * len(v), v, s=16, color="white", edgecolor=col, linewidth=1.1, zorder=3)
                px.append(pos[k])
                py.append(float(np.mean(v)))
        axes[0].plot(px, py, color=col, linewidth=2, marker="o", markersize=5, zorder=4, label=name)
        # (b) tree IoU (mean over repetitions)
        tx, ty = ([0], [z0["iou_test"]["tree"]]) if z0 else ([], [])
        for k in ks:
            m = r["fewshot_iou"].get(f"{init}_k{k}")
            if m:
                tx.append(pos[k])
                ty.append(m["tree"])
        axes[1].plot(tx, ty, color=col, linewidth=2, marker="o", markersize=5, zorder=4)
    for ax, title, ylab in ((axes[0], "(a) mIoU, 4 classes", "mIoU on the 14 test tiles"),
                            (axes[1], "(b) Trees", "tree IoU on the 14 test tiles")):
        style(ax)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(["0\n(zero-shot)"] + [str(k) for k in ks], fontsize=9)
        ax.set_xlabel("labelled Potsdam pieces (100 m × 100 m) used for fine-tuning", color=TEXT, fontsize=8.5)
        ax.set_ylabel(ylab, color=TEXT, fontsize=9)
        ax.set_title(title, loc="left", color=TEXT, fontsize=10.5)
        ax.set_xlim(-0.3, len(xs) - 0.7)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "potsdam_fewshot.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
