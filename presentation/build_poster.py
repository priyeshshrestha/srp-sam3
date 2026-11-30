"""Build the project poster (A1 or A3) as an EDITABLE draw.io file, computed only from real results.

    .venv/bin/python presentation/build_poster.py [--paper A1|A3] [--out presentation/out/poster]

Every number is read from the result files (as for the deck, nothing typed in):
  outputs/cluster/final_report/summary.json, per_class.csv   4 arms x 3 seeds, 12,000 steps, official test set
  outputs/cluster/{long_runs,ctrl_runs}/*/train_log.jsonl     training-loss curves
  outputs/cluster/long_runs/{rgb,rgbi}_s0/eval.npz            per-image mIoU of the example patch
  outputs/cluster/final_report/figures/01_*.png               real predictions (train_report rule: largest RGBI - RGB)
  outputs/runs + outputs/episodes.json                        training-free few-shot benchmark (+ predict-all baseline)
  data/FLAIR-HUB_TOY                                          sample patches (RGB, NIR, NDVI), chosen by a fixed rule
Only model facts (parameter counts, from docs/model_explained.md) and the literature list are fixed text.

Output: SRP_Group7_Poster_<paper>.drawio (text, tables, boxes and the model diagram are draw.io shapes; charts and photos
are embedded images) and poster_preview.png, an APPROXIMATE render used to check that no text overflows its box.
Font: Georgia (must be installed where the file is opened). The layout is designed in A3 units (1169 x 1654,
100 units per inch, so fontSize 15 prints at about 10.8 pt); --paper A1 (2339 x 3311, default) scales every
position, font size, line width and padding by 2 (A1 = 2 x A3 per side) and renders charts and photos at twice
the resolution, so the A1 file prints at the same relative size and sharpness.
"""
import argparse
import base64
import glob
import html
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from train.metrics import miou  # noqa: E402

W, H = 1169, 1654                     # layout units = A3 portrait; scaled to the paper at output
PAPER = {"A3": (1169, 1654), "A1": (2339, 3311)}   # portrait, 100 draw.io units per inch
K = 1.0                               # output scale (2 for A1), set in main() before build()
M, G = 28, 18                         # page margin, column gutter
FONT = "Georgia"
GREEN, GREEN2, LIGHT, PALE = "#2a4d38", "#8fb39a", "#e6eee8", "#f4f7f5"
INK, GREY, LINE = "#1e1e1e", "#5f5f5f", "#c5d3c9"
ARM_COLOUR = {"rgb": "#7d7d7d", "rgbi": GREEN, "rgb_ndvi": "#5f9e6e", "rgb_ngrdi": "#c48a3a"}
ARM_LABEL = {"rgb": "RGB", "rgbi": "NIR channel", "rgb_ndvi": "NDVI adapter", "rgb_ngrdi": "control (no NIR)"}
CLASS_NAME = {1: "building", 2: "pervious surface", 3: "impervious surface", 4: "bare soil", 5: "water",
              6: "coniferous", 7: "deciduous", 8: "brushwood", 9: "vineyard", 10: "herbaceous vegetation",
              11: "agricultural land", 12: "plowed land"}
GEORGIA = {False: "/System/Library/Fonts/Supplemental/Georgia.ttf",
           True: "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"}
GEORGIA_IT = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
LOGO = os.path.join(HERE, "assets", "uni_hildesheim_logo.png")
TEAM = ["Ali Eralp Sen", "Awais Ali", "Naman Sethi", "Priyesh Shrestha", "Samir Paudyal"]
SUPERVISORS = "Prof. Dr. Niels Landwehr, Ahmad Bdeir"
TITLE = "Few-Shot Habitat Mapping for Biodiversity Monitoring"
SUBTITLE = "Adapting SAM 3 with Near-Infrared to New Aerial and Drone Imagery"

from matplotlib import font_manager  # noqa: E402

for _f in glob.glob("/System/Library/Fonts/Supplemental/Georgia*.ttf"):
    font_manager.fontManager.addfont(_f)
CHART_RC = {"font.family": FONT, "font.size": 9, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
            "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#333333",
            "axes.unicode_minus": False}


def chart_style():
    """Re-applied before every chart: importing build_deck (few-shot numbers) changes the global rcParams."""
    plt.rcParams.update(CHART_RC)


# ============================================================================ layout model
class Poster:
    """Elements with geometry; written to draw.io XML and to an approximate PNG preview."""

    def __init__(self):
        self.el = []

    def rect(self, x, y, w, h, fill="#ffffff", stroke="none", rounded=0, dashed=False, sw=1):
        self.el.append(dict(kind="rect", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke, rounded=rounded,
                            dashed=dashed, sw=sw))

    def text(self, x, y, w, h, s, size=15, colour=INK, bold=False, italic=False, align="left", valign="top",
             fill=None, stroke=None, rounded=0, pad=0, bullets=False, line=1.25):
        self.el.append(dict(kind="text", x=x, y=y, w=w, h=h, s=s, size=size, colour=colour, bold=bold,
                            italic=italic, align=align, valign=valign, fill=fill, stroke=stroke, rounded=rounded,
                            pad=pad, bullets=bullets, line=line))

    def image(self, x, y, w, h, png_bytes, fmt="png"):
        self.el.append(dict(kind="image", x=x, y=y, w=w, h=h, data=png_bytes, fmt=fmt))

    def arrow(self, x1, y1, x2, y2, colour=GREEN, sw=2):
        self.el.append(dict(kind="arrow", x1=x1, y1=y1, x2=x2, y2=y2, colour=colour, sw=sw))

    def section(self, x, y, w, h, title, bar=34):
        """Rounded panel with a dark-green title bar; returns the inner content box (x, y, w, h)."""
        self.rect(x, y, w, h, fill="#ffffff", stroke=LINE, rounded=1, sw=1.2)
        self.text(x, y, w, bar, title, size=20, colour="#ffffff", bold=True, fill=GREEN, rounded=1, pad=14,
                  valign="middle")
        return x + 14, y + bar + 10, w - 28, h - bar - 20

    def subhead(self, x, y, w, title, h=24):
        self.text(x, y, w, h, title, size=15.5, bold=True, colour=GREEN, valign="middle")
        self.rect(x, y + h, w, 1, fill=GREEN2)
        return y + h + 7


# ---------------------------------------------------------------------------- markup -> HTML
def to_html(s, bullets=False):
    """Mini markup: **bold**, *italic*, newline = new paragraph; bullets: one <li> per line."""
    def inline(t):
        t = html.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        return re.sub(r"(?<![*\w])\*(?!\*)(.+?)\*", r"<i>\1</i>", t)
    lines = s.split("\n")
    if bullets:
        items = "".join(f'<li style="margin-bottom:{3 * K:g}px">{inline(t)}</li>' for t in lines if t.strip())
        return f'<ul style="margin:0;padding-left:{16 * K:g}px">{items}</ul>'
    return "<br>".join(inline(t) for t in lines)


def drawio_xml(p, paper):
    cells, n = [], 2

    def esc(v):
        return html.escape(v, quote=True)
    for e in p.el:
        cid = f"c{n}"
        n += 1
        if e["kind"] == "rect":
            st = (f"rounded={e['rounded']};arcSize=3;whiteSpace=wrap;html=1;fillColor={e['fill']};"
                  f"strokeColor={e['stroke']};strokeWidth={e['sw']};" + ("dashed=1;" if e["dashed"] else ""))
            cells.append(f'<mxCell id="{cid}" value="" style="{esc(st)}" vertex="1" parent="1">'
                         f'<mxGeometry x="{e["x"]:.1f}" y="{e["y"]:.1f}" width="{e["w"]:.1f}" height="{e["h"]:.1f}" '
                         'as="geometry"/></mxCell>')
        elif e["kind"] == "text":
            st = (f"text;html=1;whiteSpace=wrap;overflow=hidden;fontFamily={FONT};fontSize={e['size']};"
                  f"fontColor={e['colour']};align={e['align']};verticalAlign={e['valign']};"
                  f"spacingLeft={e['pad']:g};spacingRight={e['pad']:g};spacingTop={2 * K:g};spacingBottom={2 * K:g};"
                  f"fontStyle={(1 if e['bold'] else 0) + (2 if e['italic'] else 0)};"
                  f"fillColor={e['fill'] or 'none'};strokeColor={e['stroke'] or 'none'};rounded={e['rounded']};"
                  "arcSize=6;")
            cells.append(f'<mxCell id="{cid}" value="{esc(to_html(e["s"], e["bullets"]))}" style="{esc(st)}" '
                         f'vertex="1" parent="1"><mxGeometry x="{e["x"]:.1f}" y="{e["y"]:.1f}" width="{e["w"]:.1f}" '
                         f'height="{e["h"]:.1f}" as="geometry"/></mxCell>')
        elif e["kind"] == "image":
            b64 = base64.b64encode(e["data"]).decode()
            st = (f"shape=image;html=1;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;"
                  f"image=data:image/{e['fmt']},{b64};")
            cells.append(f'<mxCell id="{cid}" value="" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{e["x"]:.1f}" y="{e["y"]:.1f}" width="{e["w"]:.1f}" height="{e["h"]:.1f}" '
                         'as="geometry"/></mxCell>')
        elif e["kind"] == "arrow":
            st = f"endArrow=block;endFill=1;html=1;strokeColor={e['colour']};strokeWidth={e['sw']};"
            cells.append(f'<mxCell id="{cid}" value="" style="{esc(st)}" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry"><mxPoint x="{e["x1"]:.1f}" y="{e["y1"]:.1f}" '
                         f'as="sourcePoint"/><mxPoint x="{e["x2"]:.1f}" y="{e["y2"]:.1f}" as="targetPoint"/>'
                         '</mxGeometry></mxCell>')
    return (f'<mxfile host="build_poster.py" type="device"><diagram id="poster" name="Poster {paper}">'
            f'<mxGraphModel grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
            f'pageScale="1" pageWidth="{PAPER[paper][0]}" pageHeight="{PAPER[paper][1]}" background="#ffffff" math="0" shadow="0"><root>'
            '<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")


# ---------------------------------------------------------------------------- approximate preview
def _runs(t):
    """'a **b** c' -> [(word, bold, italic)] keeping markup per word."""
    out, bold, ital = [], False, False
    for tok in re.split(r"(\*\*|(?<![*\w])\*(?!\*)|(?<=\w)\*(?!\*))", t):
        if tok == "**":
            bold = not bold
        elif tok == "*":
            ital = not ital
        elif tok:
            for w in re.split(r"(\s+)", tok):
                if w and not w.isspace():
                    out.append((w, bold, ital))
                elif w:
                    out.append((" ", bold, ital))
    return out


def preview(p, path, pw, ph, S=2):
    img = Image.new("RGB", (int(pw * S), int(ph * S)), "white")
    d = ImageDraw.Draw(img)
    fonts = {}
    issues = []

    def font(size, b, i):
        k = (round(size * S), b, i)
        if k not in fonts:
            fonts[k] = ImageFont.truetype(GEORGIA_IT if (i and not b) else GEORGIA[b], k[0])
        return fonts[k]
    for e in p.el:
        if e["kind"] == "rect":
            box = [e["x"] * S, e["y"] * S, (e["x"] + e["w"]) * S, (e["y"] + e["h"]) * S]
            fill = None if e["fill"] == "none" else e["fill"]
            out = None if e["stroke"] == "none" else e["stroke"]
            if e["rounded"]:
                d.rounded_rectangle(box, radius=6 * K * S, fill=fill, outline=out, width=max(1, int(e["sw"] * S)))
            else:
                d.rectangle(box, fill=fill, outline=out, width=max(1, int(e["sw"] * S)))
        elif e["kind"] == "image":
            im = Image.open(io.BytesIO(e["data"])).convert("RGBA").resize((int(e["w"] * S), int(e["h"] * S)))
            img.paste(im, (int(e["x"] * S), int(e["y"] * S)), im)
        elif e["kind"] == "arrow":
            d.line([e["x1"] * S, e["y1"] * S, e["x2"] * S, e["y2"] * S], fill=e["colour"], width=int(e["sw"] * S))
            ang = np.arctan2(e["y2"] - e["y1"], e["x2"] - e["x1"])
            tip = np.array([e["x2"], e["y2"]]) * S
            l, wdt = 9 * K * S, 5 * K * S
            back = tip - l * np.array([np.cos(ang), np.sin(ang)])
            nrm = np.array([-np.sin(ang), np.cos(ang)]) * wdt
            d.polygon([tuple(tip), tuple(back + nrm), tuple(back - nrm)], fill=e["colour"])
        elif e["kind"] == "text":
            if e["fill"]:
                box = [e["x"] * S, e["y"] * S, (e["x"] + e["w"]) * S, (e["y"] + e["h"]) * S]
                d.rounded_rectangle(box, radius=(6 * K if e["rounded"] else 0) * S, fill=e["fill"],
                                    outline=e["stroke"] or None)
            size, lh = e["size"], e["size"] * e["line"]
            x0 = (e["x"] + e["pad"]) * S
            maxw = (e["w"] - 2 * e["pad"]) * S
            lines = []                      # each: (list of (word, b, i), indent)
            for para in e["s"].split("\n"):
                if not para.strip():
                    continue
                ind = 16 * K * S if e["bullets"] else 0
                cur, cw = [], 0
                for w, b, i in _runs(para):
                    b, i = b or e["bold"], i or e["italic"]
                    wl = font(size, b, i).getlength(w)
                    if cur and cw + wl > maxw - ind and w != " ":
                        lines.append((cur, ind, False))
                        cur, cw = [], 0
                    if not cur and w == " ":
                        continue
                    cur.append((w, b, i))
                    cw += wl
                if cur:
                    lines.append((cur, ind, True))
            total = len(lines) * lh + (3 * K * sum(1 for ln in lines if ln[2]) if e["bullets"] else 0)
            if total > e["h"] - 2 * K:
                issues.append(f"text overflows ({total:.0f} > {e['h']:.0f}): {e['s'][:60]!r}")
            y = e["y"] + 2 * K
            if e["valign"] == "middle":
                y = e["y"] + (e["h"] - total) / 2
            first_of_para = True
            for words, ind, last in lines:
                widths = [font(size, b, i).getlength(w) for w, b, i in words]
                lw = sum(widths)
                if e["align"] == "center":
                    x = e["x"] * S + (e["w"] * S - lw) / 2
                else:
                    x = x0 + ind
                if e["bullets"] and first_of_para:
                    d.text((x0 + 2 * S, y * S), "•", font=font(size, False, False), fill=e["colour"])
                for (w, b, i), ww in zip(words, widths):
                    d.text((x, y * S), w, font=font(size, b, i), fill=e["colour"])
                    x += ww
                y += lh
                first_of_para = last
                if last and e["bullets"]:
                    y += 3 * K
    img.save(path)
    return issues


# ============================================================================ data
def load_inputs(a):
    s = json.load(open(os.path.join(a.report, "summary.json")))
    pc = {}
    import csv
    for row in csv.DictReader(open(os.path.join(a.report, "per_class.csv"))):
        pc[int(row["class_id"])] = {k: float(row[k]) for k in ("rgb", "rgbi", "delta_pooled", "ci95_lo", "ci95_hi")}
        pc[int(row["class_id"])]["significant"] = row["significant"] == "1"
    return s, pc


def arm_stats(s, arm):
    v = [s["runs"][f"{arm}_s{k}"] for k in (0, 1, 2)]
    m = [r["miou"] for r in v]
    return float(np.mean(m)), float(np.std(m)), float(np.mean([r["pixel_acc"] for r in v]))   # sd as train_report


def fewshot_numbers(a):
    import build_deck as B
    res = B.Results(a.root, a.episodes, a.runs_dir, a.ndvi_dir)
    out = {"n": len(res.runs[("sam3", "1shot")]["records"]),
           "sam3": res.miou("sam3", "1shot")[0], "sam2": res.miou("sam2", "1shot")[0],
           "all": B.class_miou(res.baseline(sorted(res.episodes)))[0], "sam2_label": res.label("sam2")}
    return out


# ============================================================================ figures
def fig_bytes(fig, dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi * K, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def chart_per_class(pc, w, h):
    chart_style()
    ids = sorted(pc, key=lambda c: pc[c]["delta_pooled"])
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    y = np.arange(len(ids))
    d = np.array([pc[c]["delta_pooled"] for c in ids])
    lo = d - np.array([pc[c]["ci95_lo"] for c in ids])
    hi = np.array([pc[c]["ci95_hi"] for c in ids]) - d
    col = [GREEN if pc[c]["significant"] and pc[c]["delta_pooled"] > 0 else
           ("#b4553a" if pc[c]["significant"] else "#b9b9b9") for c in ids]
    ax.barh(y, d, color=col, height=0.66, xerr=[lo, hi], error_kw=dict(ecolor="#333333", lw=0.7, capsize=1.5))
    ax.set_yticks(y, [CLASS_NAME[c] for c in ids], fontsize=8)
    ax.axvline(0, color="#555555", lw=0.7)
    ax.set_xlabel("Δ IoU  (RGB + NIR − RGB)", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    return fig_bytes(fig)


def loss_series(run_dirs, arms):
    out = {}
    for arm in arms:
        curves = []
        for d in run_dirs:
            for p in sorted(glob.glob(os.path.join(d, f"{arm}_s[0-9]", "train_log.jsonl"))):
                rows = [json.loads(ln) for ln in open(p) if ln.strip()]
                curves.append({r["step"]: r["loss"] for r in rows if "loss" in r})
        if not curves:
            continue
        steps = sorted(set.intersection(*(set(c) for c in curves)))
        out[arm] = (np.array(steps), np.mean([[c[s] for s in steps] for c in curves], 0), len(curves))
    return out


def smooth(v, k=25):
    k = max(1, min(k, len(v)))
    return np.convolve(v, np.ones(k) / k, mode="valid")


def chart_loss(series, w, h):
    chart_style()
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    for arm in ("rgb", "rgb_ngrdi", "rgb_ndvi", "rgbi"):
        if arm in series:
            st, v, n = series[arm]
            ax.plot(st[len(st) - len(smooth(v)):], smooth(v), color=ARM_COLOUR[arm], lw=1.2,
                    label=ARM_LABEL[arm])
    ax.set_xlabel("training step", fontsize=8.5)
    ax.set_ylabel("training loss (mean of 3 seeds)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    return fig_bytes(fig)


def chart_loss_diff(series, w, h):
    chart_style()
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    st0, v0, _ = series["rgb"]
    base = dict(zip(st0, v0))
    for arm in ("rgb_ngrdi", "rgb_ndvi", "rgbi"):
        if arm in series:
            st, v, _ = series[arm]
            common = [k for k, s in enumerate(st) if s in base]
            dlt = np.array([v[k] - base[st[k]] for k in common])
            stc = st[common]
            sm = smooth(dlt, 50)
            ax.plot(stc[len(stc) - len(sm):], sm, color=ARM_COLOUR[arm], lw=1.2,
                    label=f"{ARM_LABEL[arm]} − RGB")
    ax.axhline(0, color="#555555", lw=0.7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.55 * (hi - lo))              # headroom so the legend covers no line
    ax.set_xlabel("training step", fontsize=8.5)
    ax.set_ylabel("Δ loss vs RGB (smoothed)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    return fig_bytes(fig)


def jpeg(arr, q=90):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=q)
    return buf.getvalue()


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def sample_patches(root, k=6):
    """Toy FLAIR-HUB patches by a fixed rule: most classes covering >= 5 % each, one per domain, then by name."""
    from datasets.flair import domain_of
    from train.data import load_rgbi
    rels = sorted(os.path.relpath(p, root) for p in glob.glob(os.path.join(root, "*_AERIAL_RGBI", "*", "*.tif")))
    scored = []
    for r in rels:
        x, y = load_rgbi(root, r, "rgb")
        frac = np.bincount(y.ravel(), minlength=20) / y.size
        scored.append((-(frac[1:13] >= 0.05).sum(), r))
    out, doms = [], set()
    for _, r in sorted(scored):
        if domain_of(r) not in doms:
            out.append(r)
            doms.add(domain_of(r))
        if len(out) == k:
            break
    return out


def patch_views(root, rel, size=None):
    from train.data import load_rgbi
    size = size or int(min(512, 400 * K))   # FLAIR-HUB patches are 512 px: never upsample
    x, _ = load_rgbi(root, rel, "rgb")
    x = x.astype(np.float32)
    rgb = np.clip(np.moveaxis(x[:3], 0, -1), 0, 255).astype(np.uint8)
    nir = np.clip(x[3], 0, 255).astype(np.uint8)
    ndvi = (x[3] - x[0]) / np.maximum(x[3] + x[0], 1)
    cm = plt.get_cmap("RdYlGn")
    ndvi_rgb = (cm(np.clip((ndvi + 0.2) / 0.9, 0, 1))[..., :3] * 255).astype(np.uint8)
    rs = lambda a: np.array(Image.fromarray(a).resize((size, size), Image.LANCZOS))  # noqa: E731
    return rs(rgb), rs(np.stack([nir] * 3, -1)), rs(ndvi_rgb)


def header_strip(views, w, h, S=None):
    """Real patches side by side, fading into the header green on the right."""
    S = S or int(3 * K)
    tiles = [Image.fromarray(v).resize((h * S, h * S)) for v in views]
    strip = Image.new("RGB", (w * S, h * S), GREEN)
    for k, t in enumerate(tiles):
        strip.paste(t, (k * h * S, 0))
    a = np.array(strip).astype(np.float32)
    g = np.array([int(GREEN[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    ramp = np.clip((np.arange(w * S) / (w * S) - 0.35) / 0.65, 0, 1)[None, :, None]
    a = a * (1 - ramp) + g * ramp
    a = a * 0.85 + g * 0.15 * (1 - ramp)
    return jpeg(a.astype(np.uint8))


def crop_panels(path):
    """Square image panels of a train_report figure, left to right."""
    im = np.array(Image.open(path).convert("RGB")).astype(int)
    nonwhite = (im < 240).any(-1)
    row = nonwhite[im.shape[0] // 2]
    runs, start = [], None
    for x, v in enumerate(np.r_[row, False]):
        if v and start is None:
            start = x
        elif not v and start is not None:
            if x - start > 100:
                runs.append((start, x))
            start = None
    panels = []
    for x0, x1 in runs:
        col = nonwhite[:, (x0 + x1) // 2]
        best, s0 = (0, 0), None
        for yy, v in enumerate(np.r_[col, False]):
            if v and s0 is None:
                s0 = yy
            elif not v and s0 is not None:
                if yy - s0 > best[1] - best[0]:
                    best = (s0, yy)
                s0 = None
        panels.append(im[best[0]:best[1], x0:x1].astype(np.uint8))
    return panels


def classes_in(panels, min_frac=0.005):
    from scripts.train_report import CLASS_HEX
    cols = {c: np.array([int(CLASS_HEX[c][i:i + 2], 16) for i in (1, 3, 5)]) for c in range(1, 13)}
    found = set()
    for p in panels:
        px = p.reshape(-1, 3).astype(int)
        for c, v in cols.items():
            if (np.abs(px - v).sum(1) < 30).mean() >= min_frac:
                found.add(c)
    return sorted(found), CLASS_HEX


# ============================================================================ the poster
def build(a):
    s, pc = load_inputs(a)
    st = s["setup"]
    stats = {arm: arm_stats(s, arm) for arm in ("rgb", "rgb_ngrdi", "rgb_ndvi", "rgbi")}
    dI = s["delta_rgbi_minus_rgb"]
    dN, dC, dNI = s["delta_rgbndvi_minus_rgb"], s["delta_rgbngrdi_minus_rgb"], s["delta_rgbndvi_minus_rgbi"]
    dom = s["delta_rgbi_minus_rgb_by_domain"]
    n_up = sum(1 for x in dom if x["delta"] > 0)
    fs = fewshot_numbers(a)
    best_c = max(range(1, 13), key=lambda c: pc[c]["delta_pooled"])
    forest = [c for c in (6, 7, 10) if pc[c]["significant"]]
    f4 = lambda v: f"{v:+.4f}"                                    # noqa: E731
    f3 = lambda v: f"{v:+.3f}"                                    # noqa: E731
    ci = lambda d, f=f4: f"[{f(d['ci95'][0])}, {f(d['ci95'][1])}]"  # noqa: E731

    P = Poster()
    # ---------------------------------------------------------------- header
    HH = 170
    P.rect(0, 0, W, HH, fill=GREEN)
    samples = sample_patches(a.root, 6)
    views = [patch_views(a.root, r) for r in samples]
    P.image(0, 0, 300, HH, header_strip([v[0] for v in views[3:6]], 300, HH), fmt="jpeg")
    P.text(250, 22, 700, 100, TITLE, size=38, bold=True, colour="#ffffff", line=1.15)
    P.text(250, 116, 720, 34, SUBTITLE, size=20, italic=True, colour="#e3ece5")
    P.rect(W - M - 150, 18, 150, 134, fill="#ffffff", rounded=1)
    logo = open(LOGO, "rb").read()
    P.image(W - M - 141, 23, 124, 124, logo)
    # ---------------------------------------------------------------- authors
    P.rect(0, HH, W, 82, fill=PALE)
    P.rect(0, HH + 82, W, 3, fill=GREEN2)
    P.text(M, HH + 8, W - 2 * M, 28, ", ".join(TEAM), size=19, bold=True, align="center")
    P.text(M, HH + 36, W - 2 * M, 22, f"Supervisors: {SUPERVISORS}", size=15, align="center", colour=GREY)
    P.text(M, HH + 57, W - 2 * M, 22, "Universität Hildesheim · Student Research Project 2025/26 · Group 7",
           size=15, align="center", colour=GREY)

    top, bottom = HH + 100, 1458
    LW = 382
    RX, RW = M + LW + G, W - 2 * M - LW - G
    gap = 14
    # real example patch + predictions (train_report's rule-chosen figure), used in the framework and in Results
    fig_path = sorted(glob.glob(os.path.join(a.report, "figures", "01_*.png")))[0]
    pid = os.path.basename(fig_path)[3:-4]
    panels = crop_panels(fig_path)

    # ================================================================ left column
    y = top
    h = 249
    x, yy, w, hh = P.section(M, y, LW, h, "Abstract")
    P.text(x, yy, w, hh,
           "We test whether **near-infrared (NIR)** light helps the Segment Anything Model 3 (SAM 3) map land "
           f"cover from aerial images. Training-free prompting with one example image stays near a "
           f"“predict everything” baseline, so we fine-tune SAM 3 on FLAIR-HUB with four input variants. "
           f"Adding NIR as a fourth input channel raises the test mIoU from {stats['rgb'][0]:.3f} to "
           f"**{stats['rgbi'][0]:.3f}** ({f4(dI['delta'])}, 95 % CI {ci(dI)}), in every seed and in {n_up} of "
           f"{len(dom)} unseen regions. A control without NIR gains nothing, so the gain comes from the NIR "
           "information itself; it is largest for forest and grassland.", size=13.8, line=1.25)
    y += h + gap
    h = 118
    x, yy, w, hh = P.section(M, y, LW, h, "Research question")
    P.text(x, yy, w, hh, "Does near-infrared help SAM 3 map land cover and vegetation, and how should the NIR "
           "information enter the model?", size=15.5, italic=True, line=1.3)
    y += h + gap
    h = 350
    x, yy, w, hh = P.section(M, y, LW, h, "Data: FLAIR-HUB (IGN, France)")
    P.text(x, yy, w, 40, "Aerial images at 0.2 m with four bands; whole regions are held out for testing.",
           size=13.5, line=1.22)
    gy = yy + 44
    cell = 96
    gx = x + (w - 3 * cell - 2 * 8) / 2
    for c, name in enumerate(("Colour (RGB)", "Near-infrared", "NDVI")):
        P.text(gx + c * (cell + 8), gy, cell, 20, name, size=12.5, bold=True, colour=GREEN, align="center")
    for r in range(2):
        for c in range(3):
            P.image(gx + c * (cell + 8), gy + 22 + r * (cell + 6), cell, cell, jpeg(views[r][c]), fmt="jpeg")
    P.text(x, gy + 22 + 2 * (cell + 6) + 2, w, 34, "Two FLAIR-HUB patches. NDVI: red = bare or built-up, "
           "green = dense vegetation.", size=11, colour=GREY, italic=True, line=1.2)
    y += h + gap
    h = bottom - y
    x, yy, w, hh = P.section(M, y, LW, h, "Training dynamics")
    series = loss_series([a.long_runs, a.ctrl_runs], ("rgb", "rgbi", "rgb_ndvi", "rgb_ngrdi"))
    P.text(x, yy, w, 20, "Training loss, mean of 3 seeds (no validation set during training)", size=11.5,
           italic=True, colour=GREY)
    chh = (hh - 24 - 8) / 2
    P.image(x, yy + 24, w, chh, chart_loss(series, w, chh))
    P.image(x, yy + 24 + chh + 8, w, chh, chart_loss_diff(series, w, chh))

    # ================================================================ right column: methodology
    y = top
    h = 450
    x, yy, w, hh = P.section(RX, y, RW, h, "Methodology")
    TR, FR, EDGE = "#d9eadf", "#ededed", "#8a9a8f"

    def node(x0, y0, w0, h0, t, fill, size=10.8, dashed=False, bold=False):
        P.rect(x0, y0, w0, h0, fill=fill, stroke=EDGE, rounded=1, dashed=dashed)
        P.text(x0 + 3, y0, w0 - 6, h0, t, size=size, align="center", valign="middle", line=1.12, bold=bold)
    d0 = yy + 2
    # input variants
    vw = 132
    P.text(x, d0, vw, 18, "Input variants", size=11.5, bold=True, colour=GREEN, align="center")
    variants = ["**RGB**\n3 × H × W", "**RGB + NIR**\n4 × H × W", "**RGB + NDVI adapter**\n3 × H × W + NDVI",
                "**RGB + NGRDI adapter**\ncontrol, no NIR"]
    for k, t in enumerate(variants):
        node(x, d0 + 20 + k * 43, vw, 38, t, "#ffffff", size=10.3)
    P.arrow(x + vw + 2, d0 + 104, x + vw + 16, d0 + 104)
    # patch embedding (all trained; the NIR slice is new and starts at 0)
    px0, pw0 = x + vw + 18, 80
    node(px0, d0 + 20, pw0, 78, "Patch\nembedding\n14 × 14 conv", TR, size=10.5)
    node(px0, d0 + 104, pw0, 66, "**NIR filters**\nnew, start\nat 0", TR, size=10.5)
    # image encoder: frozen ViT blocks with LoRA; NDVI adapter below (that variant only)
    ex0, ew = px0 + pw0 + 18, 222
    P.rect(ex0, d0 + 4, ew, 130, fill="#f6f6f6", stroke=EDGE, rounded=1)
    P.text(ex0, d0 + 6, ew, 20, "SAM 3 ViT encoder (frozen)", size=11.5, bold=True, align="center")
    P.arrow(px0 + pw0 + 2, d0 + 96, ex0 - 2, d0 + 96)
    bw_, bgap = 44, 10
    bx = ex0 + (ew - (4 * bw_ + 3 * bgap)) / 2
    for k, lab in enumerate(["Block 1", "Block 2", "…", "Block N"]):
        cx_ = bx + k * (bw_ + bgap)
        if lab == "…":
            P.text(cx_, d0 + 48, bw_, 56, "…", size=20, align="center", valign="middle")
        else:
            P.rect(cx_, d0 + 32, bw_, 92, fill=FR, stroke=EDGE, rounded=1)
            P.text(cx_, d0 + 36, bw_, 50, lab, size=10, align="center", valign="middle")
            P.rect(cx_ + 3, d0 + 94, bw_ - 6, 24, fill=TR, stroke=EDGE, rounded=1)
            P.text(cx_ + 3, d0 + 94, bw_ - 6, 24, "LoRA", size=10, bold=True, align="center", valign="middle")
        if k < 3:
            P.arrow(cx_ + bw_ + 1, d0 + 72, cx_ + bw_ + bgap - 1, d0 + 72, colour="#555555", sw=1.3)
    node(ex0, d0 + 146, ew, 34, "NDVI adapter (NDVI variant only):\na correction added after every block", TR,
         size=10, dashed=True)
    for k in (0, 1, 3):
        cx_ = bx + k * (bw_ + bgap) + bw_ / 2
        P.arrow(cx_, d0 + 146, cx_, d0 + 126, colour="#5f9e6e", sw=1.2)
    # semantic head + text encoder
    hx0, hw0 = ex0 + ew + 18, 98
    node(hx0, d0 + 4, hw0, 48, "Text encoder\n(frozen),\n12 class prompts", FR, size=10)
    node(hx0, d0 + 70, hw0, 80, "**Semantic head**\npixel decoder +\nprompt cross-\nattention", TR, size=10.3)
    P.arrow(hx0 + hw0 / 2, d0 + 52, hx0 + hw0 / 2, d0 + 68)
    P.arrow(ex0 + ew + 2, d0 + 100, hx0 - 2, d0 + 100)
    # output: a real predicted map (RGB + NIR model on the example patch)
    ox0 = hx0 + hw0 + 16
    ow = x + w - ox0
    P.arrow(hx0 + hw0 + 2, d0 + 100, ox0 - 2, d0 + 100)
    P.text(ox0 - 8, d0 + 4, ow + 16, 34, "**Habitat map**\n12 classes", size=10.5, align="center", line=1.1)
    P.image(ox0, d0 + 40, ow, ow, png(panels[4]))
    # next step (future work, no results): few-shot adaptation to drone data
    node(hx0, d0 + 146, x + w - hx0, 34, "Next: few-shot adaptation with a\nfew labelled drone images", "#ffffff",
         size=10, dashed=True)
    # legend
    ly_ = d0 + 190
    lx_ = x
    for fill_, lab in ((TR, "trained (about 2 % of SAM 3's 840 M parameters)"), (FR, "frozen")):
        P.rect(lx_, ly_ + 3, 18, 12, fill=fill_, stroke=EDGE)
        P.text(lx_ + 23, ly_, 330, 18, lab, size=10.8)
        lx_ += 23 + 320
    # formulas + dataset / training tables
    ry0 = ly_ + 26
    rh0 = 124

    def fraction(x0, y0, w0, name, num, den, cap):
        P.rect(x0, y0, w0, rh0, fill="#ffffff", stroke=LINE, rounded=1)
        lw_ = 76
        fw_ = w0 - lw_ - 12
        P.text(x0 + 2, y0 + 10, lw_, 52, f"**{name}** =", size=13.5, valign="middle", align="right")
        P.text(x0 + lw_ + 10, y0 + 10, fw_, 24, num, size=14, align="center", valign="middle")
        P.rect(x0 + lw_ + 12, y0 + 36, fw_ - 4, 1.3, fill=INK)
        P.text(x0 + lw_ + 10, y0 + 38, fw_, 24, den, size=14, align="center", valign="middle")
        P.text(x0 + 6, y0 + 70, w0 - 12, rh0 - 74, cap, size=10.5, italic=True, colour=GREY, align="center",
               line=1.15)
    fwid = 150
    fraction(x, ry0, fwid, "NDVI", "NIR − R", "NIR + R", "near-infrared vegetation index, fed to the NDVI adapter")
    fraction(x + fwid + 8, ry0, fwid, "NGRDI", "G − R", "G + R", "visible-only index for the control (no NIR)")

    def table(x0, y0, w0, title, rows, lw_):
        P.text(x0, y0, w0, 20, title, size=12, bold=True, colour=GREEN)
        P.rect(x0, y0 + 21, w0, 1.4, fill=INK)
        r_h = 19.5
        for k, (lab, val) in enumerate(rows):
            P.text(x0, y0 + 23 + k * r_h, lw_, r_h, lab, size=10.5, bold=True, valign="middle")
            P.text(x0 + lw_, y0 + 23 + k * r_h, w0 - lw_, r_h, val, size=10.5, valign="middle")
        P.rect(x0, y0 + 23 + len(rows) * r_h + 1, w0, 1.4, fill=INK)
    tx0 = x + 2 * (fwid + 8) + 6
    tw0 = (x + w - tx0 - 14) / 2
    table(tx0, ry0, tw0, "Dataset", [("Source", "FLAIR-HUB (IGN)"),
                                     ("Train", f"{st['n_train']:,} ({st['n_train_domains']} regions)"),
                                     ("Test", f"{st['n_test']:,} ({st['n_test_domains']} unseen)"),
                                     ("Pixel", "20 cm"), ("Classes", "12 land-cover")], 56)
    table(tx0 + tw0 + 14, ry0, tw0, "Training setup",
          [("Model", f"SAM 3 + LoRA (r = {st['lora_rank']})"), ("Steps", f"{st['steps']:,}"),
           ("Batch", f"{st['effective_batch']} images / step"), ("LR", f"{st['lr']:g}"),
           ("Seeds", f"{len(s['seeds_paired'])} per variant")], 50)
    P.text(x, ry0 + rh0 + 8, w, yy + hh - (ry0 + rh0 + 8),
           "**Fair comparison:** within a seed, all four variants see identical images, order, augmentations, "
           "prompts and starting weights; only the input differs. The NGRDI control has the same adapter "
           "without NIR, so it separates the NIR information from the extra model capacity.", size=11.3,
           line=1.2)

    # ================================================================ right column: results
    y += h + gap
    h = bottom - y
    x, yy, w, hh = P.section(RX, y, RW, h, "Results")
    # --- main table (plain, rules only) + per-class chart
    tw = 400
    cy = P.subhead(x, yy, tw, "Main results on the test set")
    cols = [("Input variant", 136), ("mIoU (± sd)", 104), ("Δ vs RGB [95 % CI]", 110), ("Pixel acc.", 50)]
    rows = [("rgb", None), ("rgb_ngrdi", dC), ("rgb_ndvi", dN), ("rgbi", dI)]
    names = {"rgb": "RGB", "rgb_ngrdi": "Control (no NIR)", "rgb_ndvi": "NDVI adapter", "rgbi": "**NIR channel**"}
    hh_, rh = 36, 44
    P.rect(x, cy, tw, 1.6, fill=INK)                           # top rule
    cx = x
    for (cname, cw_) in cols:
        P.text(cx, cy + 1, cw_, hh_, cname, size=11.5, bold=True, pad=4, valign="middle", line=1.1)
        cx += cw_
    P.rect(x, cy + hh_ + 1, tw, 0.8, fill=INK)                 # header rule
    for r, (arm, d) in enumerate(rows):
        ry = cy + hh_ + 2 + rh * r
        m, sd, pa = stats[arm]
        cells = [names[arm], f"{m:.4f} ± {sd:.4f}",
                 "–" if d is None else f"{f4(d['delta'])}{' *' if d['significant'] else ''}\n{ci(d)}",
                 f"{pa:.3f}"]
        cx = x
        for (cname, cw_), v in zip(cols, cells):
            P.text(cx, ry, cw_, rh, v, size=11.8 if "\n" not in v else 10.5, pad=4, valign="middle", line=1.1)
            cx += cw_
    tbl_bottom = cy + hh_ + 2 + 4 * rh
    P.rect(x, tbl_bottom, tw, 1.6, fill=INK)                   # bottom rule
    P.text(x, tbl_bottom + 6, w, 34, "Mean ± sd over 3 seeds; Δ pooled over seeds with a bootstrap over "
           f"{st['n_test']:,} test patches; * CI excludes 0. Chart: Δ IoU per class with 95 % CI; dark green = "
           "significant gain, red = significant loss, grey = not significant.", size=10.5, italic=True,
           colour=GREY, line=1.2)
    chx, chw = x + tw + 16, w - tw - 16
    P.subhead(chx, yy, chw, "Per-class change with NIR")
    ch_h = tbl_bottom - (yy + 32)
    P.image(chx, yy + 32, chw, ch_h, chart_per_class(pc, chw, ch_h))
    y2 = tbl_bottom + 52
    # --- key numbers (plain boxes)
    kh = 78
    kw = (w - 2 * 12) / 3
    keys = [(f4(dI["delta"]), f"mIoU from NIR\n95 % CI {f4(dI['ci95'][0])} to {f4(dI['ci95'][1])}"),
            (f"{n_up} / {len(dom)}", "unseen regions improve"),
            (f3(pc[best_c]["delta_pooled"]), f"IoU for {CLASS_NAME[best_c]}, the largest class gain")]
    for k, (big, small) in enumerate(keys):
        kx = x + k * (kw + 12)
        P.rect(kx, y2, kw, kh, fill="#ffffff", stroke=LINE, rounded=1)
        P.text(kx, y2 + 3, kw, 36, big, size=24, bold=True, colour=GREEN, align="center")
        P.text(kx + 6, y2 + 36, kw - 12, kh - 38, small, size=12, align="center", colour=INK, line=1.15)
    y2 += kh + 14
    # --- training-free few-shot (with the predict-everything baseline, as required)
    P.text(x, y2, w, 46,
           f"**Training-free few-shot** (one example image, {fs['n']} episodes, FLAIR toy subset): SAM 3 "
           f"{fs['sam3']:.3f}, SAM 2.1 {fs['sam2']:.3f} mIoU, against {fs['all']:.3f} for simply predicting "
           "everything. Each model uses its own prompting recipe (SAM 2.1: PerSAM-style; SAM 3: canvas + "
           "exemplar box). Not enough for land cover, so we fine-tune.", size=12, valign="middle", line=1.2)
    y2 += 46 + 16
    # --- qualitative example (real predictions, chosen by rule)
    per_img = {}
    for arm in ("rgb", "rgbi"):
        z = np.load(os.path.join(a.long_runs, f"{arm}_s0", "eval.npz"), allow_pickle=False)
        rels = [str(r) for r in z["rels"]]
        i = next(k for k, r in enumerate(rels) if pid in r)
        per_img[arm] = miou(z["conf"][i])
    region = "_".join(pid.split("_")[0].split("-"))
    y2 = P.subhead(x, y2, w, f"Example: where NIR helped most (test region {region}, seed 0)")
    labels = ["Colour (RGB)", "False colour (NIR, R, G)", "Ground truth",
              f"**RGB model**\npatch mIoU {per_img['rgb']:.3f}",
              f"**RGB + NIR model**\npatch mIoU {per_img['rgbi']:.3f}"]
    leg_w = 150
    pw = (w - leg_w - 10 - 4 * 8) / 5
    for k in range(5):
        px_ = x + k * (pw + 8)
        P.image(px_, y2, pw, pw, png(panels[k]))
        P.text(px_ - 4, y2 + pw + 2, pw + 8, 40, labels[k], size=10.8, align="center", line=1.1)
    present, hexes = classes_in([panels[j] for j in (2, 3, 4)])
    lx = x + w - leg_w
    ly = y2 + 2
    for c in present:
        P.rect(lx, ly + 3, 14, 12, fill=hexes[c], stroke="#777777")
        P.text(lx + 19, ly, leg_w - 19, 18, CLASS_NAME[c], size=11.5)
        ly += 20
    P.text(lx, ly + 4, leg_w, pw - (ly - y2) + 30,
           "Chosen by rule: the test patch with the largest gain from NIR.", size=10.3, italic=True, colour=GREY,
           line=1.15)
    y2 += pw + 40
    P.text(x, y2, w, 36, "The lower field is agricultural land. In colour it looks like bare soil, and the RGB model "
           "calls it plowed land; with NIR the model labels it correctly.", size=12, line=1.2)
    y2 += 40

    # ================================================================ bottom: conclusion (full width)
    by0 = bottom + gap
    bh = 1614 - by0
    x, yy, w, hh = P.section(M, by0, W - 2 * M, bh, "Conclusion and next steps")
    P.text(x, yy, w, hh,
           f"**NIR helps SAM 3:** {f4(dI['delta'])} mIoU, every seed, {n_up} of {len(dom)} unseen regions; most for "
           + ", ".join(f"{CLASS_NAME[c]} ({f3(pc[c]['delta_pooled'])})" for c in forest)
           + ". The no-NIR control gains nothing.\n"
           f"**Recommendation:** fine-tune SAM 3 with NIR as an extra input channel, simpler and better than the "
           f"NDVI adapter ({f4(-dNI['delta'])}). Training-free prompting is not enough for land cover.\n"
           "**Next:** adapt the model with a few labelled images to EU drone data with R, G, B and NIR (candidate: "
           "river island Nonnenwerth, Rhine), check how the drone camera records NIR, and derive biodiversity "
           "indicators such as habitat maps and Shannon diversity.",
           size=12.4, bullets=True, line=1.18)
    # ================================================================ footer
    P.text(M, 1620, W - 2 * M, 30,
           "**References.** Carion et al., SAM 3: Segment Anything with Concepts, arXiv:2511.16719 (2025) · "
           "Ravi et al., SAM 2, arXiv:2408.00714 (2024) · Hu et al., LoRA, ICLR 2022 · Wu, Li & Hong, VegSAM, "
           "CVPR Workshops 2026 · Garioud et al., FLAIR #1, arXiv:2211.12979; IGN, FLAIR-HUB "
           "(github.com/IGNF/FLAIR-HUB).  **Acknowledgements.** FLAIR-HUB data © IGN, Etalab Open Licence 2.0. "
           "SAM 3 by Meta, used under the SAM License. All numbers come from our own runs.",
           size=9.6, colour=GREY, line=1.2)
    return P


def scaled(P, sx, sy, k):
    """Copy of the layout with geometry scaled to the paper (x by sx, y by sy) and sizes/widths/padding by k."""
    Q = Poster()
    for e in P.el:
        e = dict(e)
        for f in ("x", "w", "x1", "x2"):
            if f in e:
                e[f] *= sx
        for f in ("y", "h", "y1", "y2"):
            if f in e:
                e[f] *= sy
        for f in ("size", "pad", "sw"):
            if f in e:
                e[f] *= k
        Q.el.append(e)
    return Q


def main():
    global K
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", choices=sorted(PAPER), default="A1")
    ap.add_argument("--report", default="outputs/cluster/final_report")
    ap.add_argument("--long_runs", default="outputs/cluster/long_runs")
    ap.add_argument("--ctrl_runs", default="outputs/cluster/ctrl_runs")
    ap.add_argument("--root", default="data/FLAIR-HUB_TOY")
    ap.add_argument("--episodes", default="outputs/episodes.json")
    ap.add_argument("--runs_dir", default="outputs/runs")
    ap.add_argument("--ndvi_dir", default="outputs/ndvi")
    ap.add_argument("--out", default="presentation/out/poster")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pw, ph = PAPER[a.paper]
    K = round(pw / W)                                # 1 for A3, 2 for A1 (fonts, lines, image resolution)
    P = scaled(build(a), pw / W, ph / H, K)
    path = os.path.join(a.out, f"SRP_Group7_Poster_{a.paper}.drawio")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(drawio_xml(P, a.paper))
    prev = f"poster_preview_{a.paper}.png"
    issues = preview(P, os.path.join(a.out, prev), pw, ph, S=2 / K)
    for e in P.el:                                   # everything must stay on the page
        x1 = e.get("x", min(e.get("x1", 0), e.get("x2", 0)))
        y1 = e.get("y", min(e.get("y1", 0), e.get("y2", 0)))
        if x1 < 0 or y1 < 0 or x1 + e.get("w", 0) > pw + 0.5 or y1 + e.get("h", 0) > ph + 0.5:
            issues.append(f"outside the page: {e['kind']} at ({x1:.0f}, {y1:.0f})")
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB) and {prev}")
    for i in issues:
        print("  ISSUE", i)


if __name__ == "__main__":
    main()
