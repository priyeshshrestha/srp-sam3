"""Diagrams for docs/model_explained.md (no data, no results: architecture only).

    python docs/model_figures.py      # writes docs/fig/model_*.png

Every size and shape in the drawings was read from facebook/sam3 (transformers 5.18.0) and train/sam3_rgbi.py.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
INK, GREY = "#1a1a1a", "#666666"
STYLE = {  # fill, edge, linestyle
    "train": ("#d4e6da", "#2a4d38", "-"),
    "new": ("#f6e2c4", "#a0612b", "-"),
    "frozen": ("#ececec", "#8a8a8a", "-"),
    "unused": ("#ffffff", "#9a9a9a", "--"),
    "data": ("#ffffff", "#1a1a1a", "-"),
}
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9})


def _box(ax, x, y, w, h, text, kind="frozen", size=8.6, bold_first=True):
    fill, edge, ls = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fill, ec=edge,
                                lw=1.3, ls=ls))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 1.6, lines[0], ha="center", va="top", fontsize=size + 0.6, weight="bold", color=INK)
        if len(lines) > 1:
            ax.text(x + w / 2, y + h - 4.3, "\n".join(lines[1:]), ha="center", va="top", fontsize=size, color=INK,
                    linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.35)


box = _box


def arrow(ax, x0, y0, x1, y1, text=None, color=INK, ls="-", rad=0.0, tx=0, ty=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=1.1,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, fontsize=7.6, color=GREY, ha="left", va="center",
                style="italic")


def legend(ax, x, y):
    items = [("train", "trained by us"), ("new", "added by us (trained)"), ("frozen", "pretrained, frozen"),
             ("unused", "not used by our forward pass")]
    for i, (k, t) in enumerate(items):
        fill, edge, ls = STYLE[k]
        ax.add_patch(FancyBboxPatch((x + i * 24, y), 3.2, 2.2, boxstyle="round,pad=0.1,rounding_size=0.4", fc=fill,
                                    ec=edge, lw=1.2, ls=ls))
        ax.text(x + i * 24 + 4.2, y + 1.1, t, va="center", fontsize=8.2, color=INK)


def canvas(w_in, h_in, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def overview():
    fig, ax = canvas(11, 10.4, 100, 100)
    box = lambda *a, **k: _box(*a, **{**k, "size": k.get("size", 8.6) + 0.8})
    # image path (left)
    box(ax, 1, 89, 42, 9, "Input patch\n512 x 512 px, uint8: R, G, B (+ NIR)", "data")
    box(ax, 1, 76.5, 42, 9, "Normalise and resize\n(x/255 - 0.5)/0.5 per band, then 1008 x 1008", "data")
    box(ax, 1, 63, 42, 10, "Patch embedding (Conv2d 14 x 14, stride 14)\n3 or 4 channels to 1024; 0.60 / 0.80 M params\n"
        "trained, learning rate x 0.1", "train")
    box(ax, 1, 51.5, 42, 8.5, "+ position embedding\n24 x 24 learned, tiled 3 x 3 to 72 x 72", "frozen")
    box(ax, 1, 32.5, 42, 16.5, "ViT backbone: 32 blocks, width 1024, 16 heads\n446 M frozen weights\n"
        "attention inside 24 x 24 windows, except\nglobal attention in blocks 7, 15, 23, 31", "frozen")
    ax.add_patch(FancyBboxPatch((3, 33.3), 38, 3.0, boxstyle="round,pad=0.1,rounding_size=0.4",
                                fc=STYLE["train"][0], ec=STYLE["train"][1], lw=1.1))
    ax.text(22, 34.8, "+ LoRA (rank 16) on q, k, v, o of every block: 4.19 M, trained", ha="center", va="center",
            fontsize=8.2, color=INK)
    box(ax, 1, 19.5, 42, 11, "FPN neck (7.8 M, frozen)\n72 x 72 x 1024 to four maps of 256 channels:\n"
        "288 x 288, 144 x 144, 72 x 72, (36 x 36: dropped)", "frozen")
    # NDVI adapter (side)
    box(ax, 1, 3, 42, 13.5, "NDVI adapter (arms rgb_ndvi, rgbi_ndvi only)\nNDVI = (NIR - R)/(NIR + R) at 1008 x 1008\n"
        "Conv2d 1 to 1024 (14 x 14) gives 72 x 72 NDVI tokens;\nadded to the output of every ViT block; 2.37 M",
        "new", size=8.2)
    arrow(ax, 22, 89, 22, 85.6)
    arrow(ax, 22, 76.5, 22, 73.1, "(B, 3|4, 1008, 1008)", tx=1)
    arrow(ax, 22, 63, 22, 60.1, "72 x 72 = 5,184 tokens x 1024", tx=1)
    arrow(ax, 22, 51.5, 22, 49.6)
    arrow(ax, 22, 32.5, 22, 30.8)
    arrow(ax, 0.6, 11, 0.6, 40, color=STYLE["new"][1], rad=-0.25)
    ax.text(-4.6, 26, "added after each of the 32 blocks", fontsize=7.6, color=STYLE["new"][1], style="italic",
            rotation=90, ha="center", va="center")

    # prompt path (right)
    box(ax, 56, 89, 43, 9, "12 class phrases (fixed before any result)\n'building', 'lawn', ..., 'conifer tree', ...",
        "data")
    box(ax, 56, 76.5, 43, 9, "Text encoder (353.5 M): run ONCE, then deleted\ncached: 12 phrases x 32 tokens x 256",
        "frozen")
    box(ax, 56, 54, 43, 18.5, "DETR encoder: 6 layers, width 256, 9.47 M\n"
        "input: the 72 x 72 map (5,184 tokens) + position\n"
        "per layer: self-attention over all 5,184 tokens,\n"
        "cross-attention to the prompt's text tokens,\n"
        "MLP 256 to 2048 to 256\n"
        "(image encoded once, repeated per prompt)", "train")
    box(ax, 56, 28, 43, 22, "Mask decoder, semantic path: 2.04 M\n"
        "1. prompt cross-attention (image looks at text)\n"
        "2. pixel decoder: 72 to 144 to 288,\n"
        "    + skip connections from the FPN maps,\n"
        "    3 x 3 conv + GroupNorm + ReLU per stage\n"
        "3. semantic projection: 1 x 1 conv, 257 params\n"
        "output: 1 logit per pixel, 288 x 288, per prompt", "train")
    box(ax, 56, 14.5, 43, 10.5, "Output per (image, prompt)\ntraining: upsample to 512, BCE + Dice vs class mask\n"
        "test: run all 12 prompts, pixel = argmax", "data")
    arrow(ax, 77.5, 89, 77.5, 85.6)
    arrow(ax, 77.5, 76.5, 77.5, 72.6, "text features", tx=1)
    arrow(ax, 77.5, 54, 77.5, 50.1)
    arrow(ax, 77.5, 28, 77.5, 25.1, "(B, prompts, 288, 288)", tx=1)
    # FPN to DETR / decoder
    arrow(ax, 43.2, 27.5, 55.8, 60, rad=-0.15)
    ax.text(50.6, 47, "72 x 72\nmap", fontsize=7.6, color=GREY, style="italic", ha="left")
    arrow(ax, 43.2, 23, 55.8, 34, rad=0.05)
    ax.text(47.5, 22.5, "288 and 144\nmaps", fontsize=7.6, color=GREY, style="italic", ha="left")
    # unused parts
    box(ax, 56, 2.5, 43, 9, "Not used by the semantic head (frozen, never run)\nDETR decoder 11.6 M, geometry encoder 8.1 M,\n"
        "box scoring 1.2 M, instance-mask parts 0.26 M", "unused", size=8.1)
    legend(ax, 2, -4)
    ax.set_ylim(-5, 100)
    ax.set_xlim(-7, 100)
    save(fig, "model_overview.png")


def vit_block():
    fig, ax = canvas(11, 6.6, 100, 70)
    box(ax, 2, 56, 20, 8, "x  (B, 72, 72, 1024)", "data", bold_first=False, size=9)
    box(ax, 30, 56, 16, 8, "LayerNorm 1", "frozen", bold_first=False, size=9)
    # attention block with 4 projections
    box(ax, 30, 22, 40, 30, "Attention (16 heads x 64), RoPE positions\nwindowed (24 x 24) or global:  softmax(q k^T / 8) v", "frozen")
    for i, n in enumerate(("q_proj", "k_proj", "v_proj")):
        box(ax, 32 + i * 12.6, 33, 11.4, 9, f"{n}\nW + B A", "train", size=8)
    box(ax, 32, 24, 36.6, 6.5, "o_proj   W + B A", "train", bold_first=False, size=8.4)
    box(ax, 76, 34, 21, 12, "+ x (residual)\nthen LayerNorm 2,\nMLP 1024-4736-1024,\n+ residual again", "frozen", size=8.2)
    box(ax, 76, 13, 21, 12, "NDVI adapter (if on)\nout += shared(GELU(\nper_block_i(ndvi_tok)))", "new", size=8.2)
    box(ax, 76, 0, 21, 8, "output of block i", "data", bold_first=False, size=9)
    arrow(ax, 22, 60, 29.8, 60)
    arrow(ax, 38, 56, 38, 52.1)
    arrow(ax, 70, 37, 75.8, 39)
    arrow(ax, 86.5, 34, 86.5, 25.1)
    arrow(ax, 86.5, 13, 86.5, 8.1)
    # LoRA detail inset
    box(ax, 2, 2, 66, 15, "LoRA on each projection:  y = W x + (alpha/r) B (A x),  alpha/r = 16/16 = 1\n"
        "W: 1024 x 1024 pretrained, frozen (1,048,576 numbers)\n"
        "A: 16 x 1024 (random start)   B: 1024 x 16 (starts at ZERO, so the block is unchanged at step 0)\n"
        "trained per projection: 32,768 numbers (3.1 % of W);  4 projections x 32 blocks = 4.19 M", "train", size=8.2)
    legend(ax, 2, -5.5)
    ax.set_ylim(-6.5, 66)
    save(fig, "model_vit_block.png")


def patch_embed():
    fig, ax = canvas(11, 4.4, 100, 44)
    for i, (c, col) in enumerate((("R", "#d98c8c"), ("G", "#8cbf8c"), ("B", "#8ca6d9"), ("NIR", "#b08cd9"))):
        ax.add_patch(plt.Rectangle((2 + i * 2.2, 22 - i * 2.2), 14, 14, fc=col, ec=INK, lw=0.8, alpha=0.9))
        ax.text(2 + i * 2.2 + 0.8, 22 - i * 2.2 + 12.4, c, fontsize=8, color=INK, weight="bold")
    ax.text(11, 6.5, "one 14 x 14 patch\nof the 1008 x 1008 image\n(4 bands)", ha="center", fontsize=8.2, color=INK)
    arrow(ax, 26, 24, 33, 24)
    box(ax, 33.5, 11, 33, 26, "Filter k (one of 1024)\nweights (4, 14, 14)\n\n"
        "R, G, B slices: copied from SAM 3\nNIR slice: all ZERO at step 0\n\n"
        "token[k] = sum over R,G,B,NIR of\n(filter slice) x (patch pixels)", "train", size=8.4)
    arrow(ax, 67, 24, 74, 24)
    box(ax, 74.5, 13, 24, 22, "one token\n1024 numbers\n(one per filter)\n\n72 x 72 tokens\nper image", "data", size=8.4)
    save(fig, "model_patch_embed.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    overview()
    vit_block()
    patch_embed()
