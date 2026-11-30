"""Training-loss curves of the 12 final runs (4 arms x 3 seeds), from each run's train_log.jsonl.

    python docs/loss_figures.py --runs outputs/cluster/long_runs outputs/cluster/ctrl_runs

Each log line is the mean loss over 20 optimizer steps (8 images each). Resumed runs may repeat steps; the last
record per step wins. All arms see the same images in the same order per seed, so the per-step loss difference
between two arms of the same seed is a paired comparison. Writes docs/fig/loss_curves.png and loss_diff.png.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # categorical slots 1-4 (adjacent-validated, light)
ARMS = [("rgb", "RGB"), ("rgbi", "RGB + NIR channel"), ("rgb_ndvi", "RGB + NDVI adapter"),
        ("rgb_ngrdi", "RGB + visible-index adapter (control)")]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
SMOOTH = 25            # log records (x 20 steps = 500 steps)


def load(path):
    by = {}
    for line in open(path):
        r = json.loads(line)
        by[r["step"]] = r
    steps = np.array(sorted(by))
    return steps, np.array([by[s]["loss"] for s in steps]), np.array([by[s]["lr"] for s in steps])


def smooth(y, k=SMOOTH):
    pad = np.concatenate([np.full(k // 2, y[0]), y, np.full(k - 1 - k // 2, y[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["outputs/cluster/long_runs", "outputs/cluster/ctrl_runs"])
    a = ap.parse_args()
    runs = {}
    for d in a.runs:
        for tag in sorted(os.listdir(d)):
            f = os.path.join(d, tag, "train_log.jsonl")
            if os.path.exists(f):
                runs[tag] = load(f)
    os.makedirs(OUT, exist_ok=True)

    # 1. loss curves (mean of seeds, smoothed) + learning rate
    fig, (ax, axl) = plt.subplots(2, 1, figsize=(9, 6), dpi=200, height_ratios=[3, 1], sharex=True)
    style(ax)
    style(axl)
    for j, (arm, name) in enumerate(ARMS):
        seeds = [runs[f"{arm}_s{k}"] for k in range(3) if f"{arm}_s{k}" in runs]
        steps = seeds[0][0]
        ys = np.array([smooth(s[1]) for s in seeds])
        ax.fill_between(steps, ys.min(0), ys.max(0), color=SLOT[j], alpha=0.15, linewidth=0)
        ax.plot(steps, ys.mean(0), color=SLOT[j], linewidth=2, label=f"{name} ({len(seeds)} seeds)")
    ax.set_ylabel("training loss (smoothed over 500 steps)", color=TEXT, fontsize=9)
    ax.set_title("Training loss of the final runs: mean of 3 seeds, band = lowest to highest seed", loc="left",
                 color=TEXT, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    s0 = runs["rgb_s0"]
    axl.plot(s0[0], s0[2], color=TEXT2, linewidth=2)
    axl.set_ylabel("learning rate", color=TEXT, fontsize=9)
    axl.set_xlabel("training step (8 images per step)", color=TEXT, fontsize=9)
    axl.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "loss_curves.png"))
    plt.close(fig)

    # 2. paired loss difference against RGB (same seed = same images), smoothed, mean of seeds
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    style(ax)
    ax.axhline(0, color=TEXT2, linewidth=1)
    for j, (arm, name) in enumerate(ARMS[1:], start=1):
        diffs = []
        for k in range(3):
            if f"{arm}_s{k}" not in runs:
                continue
            (sa, la, _), (sb, lb, _) = runs[f"{arm}_s{k}"], runs[f"rgb_s{k}"]
            common = np.intersect1d(sa, sb)
            d = la[np.searchsorted(sa, common)] - lb[np.searchsorted(sb, common)]
            diffs.append(smooth(d))
        diffs = np.array(diffs)
        ax.fill_between(common, diffs.min(0), diffs.max(0), color=SLOT[j], alpha=0.15, linewidth=0)
        ax.plot(common, diffs.mean(0), color=SLOT[j], linewidth=2, label=f"{name} − RGB")
    ax.set_ylabel("loss difference to RGB (smoothed)", color=TEXT, fontsize=9)
    ax.set_xlabel("training step", color=TEXT, fontsize=9)
    ax.set_title("Paired training-loss difference against RGB (same images per seed; below 0 = lower loss than RGB)",
                 loc="left", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "loss_diff.png"))
    plt.close(fig)

    for arm, name in ARMS:
        last = [runs[f"{arm}_s{k}"][1][-50:].mean() for k in range(3) if f"{arm}_s{k}" in runs]
        first = [runs[f"{arm}_s{k}"][1][:5].mean() for k in range(3) if f"{arm}_s{k}" in runs]
        print(f"{name:40s} loss first 100 steps {np.mean(first):.3f}  last 1000 steps {np.mean(last):.4f} "
              f"(seeds {', '.join(f'{v:.4f}' for v in last)})")
    print("wrote docs/fig/loss_curves.png, docs/fig/loss_diff.png")


if __name__ == "__main__":
    main()
