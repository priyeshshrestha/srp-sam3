"""Tests for the training experiment (SAM 3, RGB vs RGB+NIR). No data, GPU or weights needed.

    python tests/test_train.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from train.data import make_split, sample_prompts, split_hash
from train.data import test_subset as subset_of_test  # noqa: E402
from train.metrics import confusion, iou_per_class, miou, paired_bootstrap_delta  # noqa: E402
from train.sam3_rgbi import (  # noqa: E402
    CLASSES, LoRALinear, TinySeg, add_lora, load_trainable, trainable_state, widen_conv,
)


def test_widen_conv_is_exact_noop_with_zero_nir():
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 8, 14, 14, bias=False)
    wide = widen_conv(conv, 4)
    x = torch.randn(2, 3, 56, 56)
    nir = torch.randn(2, 1, 56, 56)
    assert wide.weight.shape == (8, 4, 14, 14)
    assert torch.equal(wide(torch.cat([x, nir], 1)), conv(x))
    out = wide(torch.cat([x, nir], 1)).sum()
    out.backward()
    assert wide.weight.grad[:, 3].abs().sum() > 0, "zero-initialised NIR filters must still get gradient"


def test_lora_is_exact_noop_at_init_and_trains():
    torch.manual_seed(0)
    block = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
    block.q_proj = nn.Linear(16, 16)
    x = torch.randn(4, 16)
    ref = block.q_proj(x)
    assert add_lora(block, names=("q_proj",), rank=4) == 1
    assert isinstance(block.q_proj, LoRALinear)
    assert torch.allclose(block.q_proj(x), ref)
    block.q_proj(x).sum().backward()
    assert block.q_proj.lora_b.grad.abs().sum() > 0


def test_split_holds_out_whole_domains():
    rels = [f"D{d:03d}_2021/aerial/Z1/IMG_{d}{k}.tif" for d in range(1, 11) for k in range(5)]
    s = make_split(rels, mode="auto", test_frac=0.2, seed=0)
    assert s["mode"] == "domain" and not s["domain_overlap"]
    assert len(s["test_domains"]) == 2 and len(s["test"]) == 10
    assert make_split(rels, mode="domain", seed=0)["sha"] == s["sha"], "split must be deterministic"
    assert split_hash(s) == s["sha"]
    off = ["train/D001_2021/IMG_1.tif", "train/D002_2021/IMG_2.tif", "flair_1_aerial_test/D003_2021/IMG_3.tif"]
    o = make_split(off, mode="auto")
    assert o["mode"] == "official" and o["test"] == ["flair_1_aerial_test/D003_2021/IMG_3.tif"]
    sub = subset_of_test(s, 4)
    assert len(sub) == 4 and sub == subset_of_test(s, 4)


def test_official_hub_csv_split():
    tmp = tempfile.mkdtemp()
    hdr = "patch_id;AERIAL_LABEL-COSIA;AERIAL_RGBI\n"

    def row(dom, k):
        return f"{dom}_AA-S1-1_1-{k};x;../{dom}_AERIAL_RGBI/AA-S1-1/{dom}_AERIAL_RGBI_AA-S1-1_1-{k}.tif\n"
    with open(os.path.join(tmp, "FLAIR-HUB_TRAIN.csv"), "w") as fh:
        fh.write(hdr + "".join(row("D001-2020", k) for k in range(3)) + row("D009-2020", 0))
    with open(os.path.join(tmp, "FLAIR-HUB_TEST.csv"), "w") as fh:
        fh.write(hdr + "".join(row("D002-2021", k) for k in range(2)))
    with open(os.path.join(tmp, "FLAIR-HUB_VALID.csv"), "w") as fh:
        fh.write(hdr + row("D001-2020", 7))
    on_disk = [f"{d}_AERIAL_RGBI/AA-S1-1/{d}_AERIAL_RGBI_AA-S1-1_1-{k}.tif"
               for d, ks in (("D001-2020", (0, 1, 2, 7)), ("D002-2021", (0, 1))) for k in ks]
    from datasets.flair import domain_of
    assert domain_of("D054057-2018_AERIAL_RGBI/AA-S1-1/D054057-2018_AERIAL_RGBI_AA-S1-1_1-1.tif") == "D054057_2018"
    s = make_split(on_disk, mode="auto", csv_dir=tmp)
    assert s["mode"] == "hub_csv", s["mode"]
    assert len(s["train"]) == 3 and len(s["test"]) == 2, "D009 is not on disk; the VALID patch is unused"
    assert s["n_unassigned"] == 1 and s["test_domains"] == ["D002_2021"]
    assert make_split(on_disk, mode="auto", csv_dir=None)["mode"] == "domain", "no CSVs -> domain split"

    from scripts.download_flair_hub import select_domains
    per = {"train": {"A": 1, "B": 1, "C": 1, "T": 1}, "test": {"T": 1}}
    test, train, total = select_domains(per, {"A": 4.0, "B": 4.0, "C": 1.0, "T": 3.0}, budget_gb=8.0)
    assert test == ["T"] and "T" not in train and total <= 8.0 and len(train) >= 1
    try:
        select_domains(per, {"A": 1.0, "T": 9.0}, budget_gb=8.0)
        raise AssertionError("a budget smaller than the test set must be refused")
    except ValueError:
        pass


def test_nir_weight_report():
    import scripts.nir_diagnostic as nd
    from train.sam3_rgbi import PATCH_EMBED
    tmp = tempfile.mkdtemp()
    torch.manual_seed(0)
    w0 = torch.randn(8, 3, 14, 14)
    w = torch.cat([w0 * 1.1, 0.5 * w0[:, :1]], 1)               # RGB scaled by 1.1, NIR = half of R
    os.makedirs(os.path.join(tmp, "rgbi_s0"))
    torch.save({"trainable": {f"model.{PATCH_EMBED}.weight": w}}, os.path.join(tmp, "rgbi_s0", "final.pt"))
    orig = nd.pretrained_patch_embed
    nd.pretrained_patch_embed = lambda: w0
    try:
        r = nd.weight_report({"rgbi_s0": os.path.join(tmp, "rgbi_s0")})["rgbi_s0"]
    finally:
        nd.pretrained_patch_embed = orig
    assert abs(r["rgb_rel_change"] - 0.1) < 1e-5
    assert abs(r["norm_NIR"] - 0.5 * float(w0[:, 0].norm())) < 1e-4
    assert 0 < r["nir_over_mean_rgb"] < 1


def test_ndvi_tinyseg_noop_and_trainable():
    from train.sam3_rgbi import TinySeg, ndvi_from_normalised
    torch.manual_seed(0)
    plain, ndvi = TinySeg(4), TinySeg(4, ndvi=True)
    ndvi.load_state_dict({**plain.state_dict(), **{k: v for k, v in ndvi.state_dict().items() if k.startswith("ndvi")}})
    x = torch.rand(1, 4, 64, 64) * 2 - 1
    idx = torch.tensor([[0, 5]])
    assert torch.equal(plain(x, idx), ndvi(x, idx)), "zero-initialised NDVI branch must be a no-op"
    raw = torch.tensor([0.5, 0.0, 0.0, 1.0]).view(1, 4, 1, 1)            # R=0.5, G=B=0, NIR=1.0 (in [0, 1])
    nd = ndvi_from_normalised(raw * 2 - 1)
    assert abs(float(nd) - (1.0 - 0.5) / (1.0 + 0.5)) < 1e-3, "NDVI of NIR=1, R=0.5 is 1/3"
    with torch.no_grad():
        ndvi.ndvi_conv.weight.normal_()
    ndvi(x, idx).sum().backward()
    assert ndvi.ndvi_conv.weight.grad.abs().sum() > 0


def test_rgb_ndvi_reads_nir_only_through_the_adapter():
    from train.sam3_rgbi import TinySeg
    torch.manual_seed(0)
    plain = TinySeg(3)                                           # the RGB model: 3-channel input
    veg = TinySeg(3, ndvi=True, input_channels=4)               # VegSAM-style: 4-band input, ViT reads RGB only
    veg.load_state_dict({**plain.state_dict(), **{k: v for k, v in veg.state_dict().items() if k.startswith("ndvi")}})
    x = torch.rand(1, 4, 64, 64) * 2 - 1
    idx = torch.tensor([[1, 4]])
    assert torch.equal(veg(x, idx), plain(x[:, :3], idx)), "at init the NIR band changes nothing"
    with torch.no_grad():
        veg.ndvi_conv.weight.normal_()
    changed = veg(x, idx)
    x2 = x.clone(); x2[:, 3] = -x2[:, 3]
    assert not torch.equal(changed, veg(x2, idx)), "after training the adapter makes NIR matter"
    assert not torch.equal(veg(x, idx)[0], plain(x[:, :3], idx)[0])


def test_rgb_ngrdi_control_adapter_sees_no_nir():
    """The control arm: same adapter, visible-only index (G-R)/(G+R); a no-op at init; NIR can never matter."""
    from train.data import ADAPTER_INDEX, CHANNELS, PATCH_CHANNELS, adapter_index
    from train.sam3_rgbi import TinySeg, ngrdi_from_normalised
    assert CHANNELS["rgb_ngrdi"] == PATCH_CHANNELS["rgb_ngrdi"] == 3
    assert adapter_index("rgb_ngrdi") == "ngrdi" and adapter_index("rgb_ndvi") == "ndvi" and adapter_index("rgbi") is None
    assert set(ADAPTER_INDEX) == {"rgb_ndvi", "rgbi_ndvi", "rgb_ngrdi"}
    raw = torch.tensor([0.25, 0.75, 0.1]).view(1, 3, 1, 1)            # R, G, B in [0, 1]
    assert abs(float(ngrdi_from_normalised(raw * 2 - 1)) - (0.75 - 0.25) / (0.75 + 0.25)) < 1e-3
    torch.manual_seed(0)
    plain, ctrl = TinySeg(3), TinySeg(3, adapter="ngrdi")
    ctrl.load_state_dict({**plain.state_dict(), **{k: v for k, v in ctrl.state_dict().items() if k.startswith("ndvi")}})
    x = torch.rand(1, 3, 64, 64) * 2 - 1
    idx = torch.tensor([[2, 6]])
    assert torch.equal(plain(x, idx), ctrl(x, idx)), "zero-initialised control adapter must be a no-op"
    with torch.no_grad():
        ctrl.ndvi_conv.weight.normal_()
    out = ctrl(x, idx)
    assert not torch.equal(out, plain(x, idx)), "after training the visible index matters"
    x4 = torch.cat([x, torch.rand(1, 1, 64, 64)], 1)                  # even if a 4th band were passed, it is unused
    assert torch.equal(ctrl(x4, idx), out)
    ndvi = TinySeg(3, adapter="ndvi", input_channels=4)
    assert ndvi.adapter_index == "ndvi" and TinySeg(4, ndvi=True).adapter_index == "ndvi"   # old call style still works
    try:
        TinySeg(3, adapter="evi")
        raise AssertionError("unknown index must be refused")
    except ValueError:
        pass


def test_focus_weights_and_schedule():
    from train.data import focus_hash, focus_weights, sample_prompts
    counts = {"a": {1: 900, 6: 100}, "b": {6: 800, 7: 200}, "c": {1: 1000}}
    w = focus_weights(counts, ["a", "b", "c"], priority=[6, 7], floor=0.1)
    assert abs(w["a"] - 0.2) < 1e-9 and abs(w["b"] - 1.1) < 1e-9 and abs(w["c"] - 0.1) < 1e-9
    f = {"priority": [6, 7], "floor": 0.1, "split_sha": "x", "weights": w}
    assert focus_hash(f) == focus_hash(dict(f)) and focus_hash({**f, "floor": 0.2}) != focus_hash(f)
    # priority classes are prompted first
    y = np.zeros((100, 100), np.int64)
    y[:, :40], y[:, 40:70], y[:, 70:] = 1, 6, 3
    rng = np.random.default_rng(0)
    pr = [CLASSES.index(6)]
    for _ in range(20):
        cls = sample_prompts(y, 3, rng, pr)
        assert CLASSES.index(6) in cls.tolist() and len(set(cls.tolist())) == 3


def test_focused_schedule_is_paired_and_biased():
    try:
        import tifffile
    except ImportError:
        print("  (tifffile missing: skipped focused schedule test)")
        return
    from train.data import TrainSchedule
    tmp = tempfile.mkdtemp()
    rels, rng = [], np.random.default_rng(0)
    for k in range(4):
        d = os.path.join(tmp, "D001_2020", "aerial", "Z1"); m = os.path.join(tmp, "D001_2020", "labels", "Z1")
        os.makedirs(d, exist_ok=True); os.makedirs(m, exist_ok=True)
        tifffile.imwrite(os.path.join(d, f"IMG_{k}.tif"), rng.integers(0, 255, (5, 64, 64), dtype=np.uint8),
                         planarconfig="separate", photometric="minisblack")
        tifffile.imwrite(os.path.join(m, f"MSK_{k}.tif"), np.full((64, 64), 6 if k == 0 else 1, np.uint8))
        rels.append(f"D001_2020/aerial/Z1/IMG_{k}.tif")
    w = [1.0, 0.01, 0.01, 0.01]
    a = TrainSchedule(tmp, rels, "rgb", "rgbi", seed=3, n_items=60, weights=w, priority_idx=[5])
    b = TrainSchedule(tmp, rels, "rgb", "rgbi_ndvi", seed=3, n_items=60, weights=w, priority_idx=[5])
    assert (a.order == b.order).all() and (a.order == 0).mean() > 0.8, "weighted draws favour patch 0"
    for i in range(0, 60, 7):
        assert torch.equal(a[i][0], b[i][0]) and torch.equal(a[i][1], b[i][1])
    resumed = TrainSchedule(tmp, rels, "rgb", "rgbi", seed=3, n_items=60, start_item=30, weights=w, priority_idx=[5])
    assert torch.equal(resumed[0][0], a[30][0]), "resume continues the same focused schedule"


def test_prompt_sampling():
    y = np.zeros((100, 100), np.int64) + 6
    y[:, :30] = 1
    rng = np.random.default_rng(0)
    for _ in range(20):
        cls = sample_prompts(y, 3, rng)
        assert len(cls) == 3 and len(set(cls.tolist())) == 3
        present = {c for c in cls.tolist() if CLASSES[c] in (1, 6)}
        assert len(present) == 2, "with 2 classes present and 3 prompts: 2 present + 1 absent"
    all_present = np.repeat(np.arange(1, 13), 834)[:10000].reshape(100, 100)
    assert len(sample_prompts(all_present, 3, rng)) == 3


def test_metrics():
    gt = np.array([[1, 1, 2, 2], [1, 1, 2, 13]])
    pred = np.array([[1, 1, 1, 2], [1, 1, 2, 5]])
    c = confusion(pred, gt)
    assert c.sum() == 7, "class 13 pixels are ignored"
    iou = iou_per_class(c)
    assert abs(iou[0] - 4 / 5) < 1e-9 and abs(iou[1] - 2 / 3) < 1e-9
    assert abs(miou(c) - (4 / 5 + 2 / 3) / 2) < 1e-9
    perfect = np.stack([confusion(gt, gt)] * 30)
    worse = np.stack([c] * 30)
    bs = paired_bootstrap_delta(worse, perfect, n_boot=50)
    assert bs["delta"] > 0 and bs["ci95"][0] > 0
    same = paired_bootstrap_delta(worse, worse, n_boot=20)
    assert same["delta"] == 0 and not same["significant"]
    pc = bs["per_class"]
    assert pc[1]["delta"] > 0 and pc[1]["significant"] and pc[3]["delta"] is None, "per-class deltas + CIs"


def test_figure_rule_skips_single_class_patches():
    from scripts.train_report import eligible_for_figures, select_figures
    single = confusion(np.full((10, 10), 4), np.full((10, 10), 4))          # one class: mIoU 1.0
    scene = np.zeros((10, 10), int)
    scene[:, :3], scene[:, 3:6], scene[:, 6:] = 1, 6, 10
    pred = scene.copy()
    pred[:, 3:6] = 7                                                        # one class wrong
    multi = confusion(pred, scene)
    conf = np.stack([single, multi, multi])
    ok = eligible_for_figures(conf)
    assert ok.tolist() == [False, True, True]
    picks = select_figures(np.array([0.0, 0.3, 0.5]), np.array([1.0, 0.6, 0.5]), n=2, eligible=ok)
    assert [i for i, _ in picks] == [1, 2], "the single-class patch must never be picked"


def test_trainable_state_roundtrip():
    a, b = TinySeg(4), TinySeg(4)
    st = trainable_state(a)
    load_trainable(b, st)
    x = torch.randn(1, 4, 32, 32)
    idx = torch.tensor([[0, 3]])
    assert torch.equal(a(x, idx), b(x, idx))
    try:
        load_trainable(TinySeg(3), st)
        raise AssertionError("loading a 4-channel checkpoint into a 3-channel model must fail")
    except RuntimeError:
        pass


def test_chunked_prediction_matches_one_pass():
    from train.sam3_rgbi import predict_classes
    torch.manual_seed(0)
    net = TinySeg(4).eval()
    x = torch.randn(2, 4, 64, 64)
    full = net(x, torch.arange(12).unsqueeze(0).expand(2, -1))
    expect = torch.nn.functional.interpolate(full, size=(64, 64), mode="bilinear", align_corners=False).argmax(1) + 1
    for chunk in (1, 4, 5, 12):
        assert torch.equal(predict_classes(net, x, (64, 64), chunk=chunk), expect), chunk


def test_schedule_is_paired_across_channels():
    try:
        import tifffile
    except ImportError:
        print("  (tifffile missing: skipped schedule pairing test)")
        return
    from train.data import TrainSchedule
    tmp = tempfile.mkdtemp()
    rels = []
    rng = np.random.default_rng(0)
    for k in range(4):
        d = os.path.join(tmp, "D001_2020", "aerial", "Z1")
        m = os.path.join(tmp, "D001_2020", "labels", "Z1")
        os.makedirs(d, exist_ok=True)
        os.makedirs(m, exist_ok=True)
        tifffile.imwrite(os.path.join(d, f"IMG_{k}.tif"), rng.integers(0, 255, (5, 64, 64), dtype=np.uint8),
                         planarconfig="separate", photometric="minisblack")  # one page, 5 bands (rasterio reads it as such)
        tifffile.imwrite(os.path.join(m, f"MSK_{k}.tif"), rng.integers(1, 13, (64, 64), dtype=np.uint8))
        rels.append(f"D001_2020/aerial/Z1/IMG_{k}.tif")
    a = TrainSchedule(tmp, rels, "rgb", "rgb", seed=3, n_items=10)
    b = TrainSchedule(tmp, rels, "rgb", "rgbi", seed=3, n_items=10)
    for i in range(10):
        xa, ca, ta, va = a[i]
        xb, cb, tb, vb = b[i]
        assert xa.shape[0] == 3 and xb.shape[0] == 4
        assert torch.equal(xa, xb[:3]) and torch.equal(ca, cb) and torch.equal(ta, tb), \
            "RGB and RGBI runs must see the same image, augmentation and prompts"
    resumed = TrainSchedule(tmp, rels, "rgb", "rgbi", seed=3, n_items=10, start_item=6)
    assert torch.equal(resumed[0][0], b[6][0]), "resuming must continue the same schedule"
    # rgbi_nirjit: identical to rgbi except the NIR band, scaled by a gain in NIR_GAIN; deterministic and resumable
    from train.data import NIR_GAIN, TestSet, nir_gain, scale_nir
    j = TrainSchedule(tmp, rels, "rgb", "rgbi_nirjit", seed=3, n_items=10)
    lo, hi = NIR_GAIN["rgbi_nirjit"]
    gains = []
    for i in range(10):
        xb, cb, tb, vb = b[i]
        xj, cj, tj, vj = j[i]
        assert torch.equal(xb[:3], xj[:3]) and torch.equal(cb, cj) and torch.equal(tb, tj) and torch.equal(vb, vj), \
            "rgbi and rgbi_nirjit must see the same image, augmentation and prompts"
        g = nir_gain("rgbi_nirjit", 3, i)
        gains.append(g)
        assert lo <= g <= hi
        # same rotation/flip: the scaled NIR equals scale_nir applied to rgbi's (already augmented) NIR band
        assert torch.equal(xj, torch.from_numpy(scale_nir(xb.numpy(), g))), "NIR gain must be the only difference"
    assert len(set(round(g, 6) for g in gains)) == 10 and min(gains) < 1 < max(gains), gains
    assert nir_gain("rgbi", 3, 0) is None and nir_gain("rgbi_nirjit", 3, 4) == gains[4]
    assert torch.equal(TrainSchedule(tmp, rels, "rgb", "rgbi_nirjit", seed=3, n_items=10, start_item=6)[0][0], j[6][0])
    # test images are never jittered; the stress test scales NIR only
    t1, t2 = TestSet(tmp, rels, "rgb", "rgbi_nirjit"), TestSet(tmp, rels, "rgb", "rgbi", nir_scale=1.6)
    t0 = TestSet(tmp, rels, "rgb", "rgbi")
    assert torch.equal(t1[0][0], t0[0][0])
    assert torch.equal(t2[0][0][:3], t0[0][0][:3]) and not torch.equal(t2[0][0][3], t0[0][0][3])


def test_scale_nir_clips_and_keeps_rgb():
    from train.data import scale_nir
    x = np.array([[[10, 200]], [[20, 20]], [[30, 30]], [[100, 200]]], dtype=np.uint8)     # (4, 1, 2)
    y = scale_nir(x, 1.6)
    assert y.dtype == np.uint8 and np.array_equal(y[:3], x[:3]) and list(y[3, 0]) == [160, 255]
    assert list(scale_nir(x, 0.6)[3, 0]) == [60, 120] and np.array_equal(scale_nir(x[:3], 2.0), x[:3])
    assert list(x[3, 0]) == [100, 200], "scale_nir must not modify its input"


def test_nir_stress_report_pairs_by_image():
    """Normal evals are cut to the stress subset; the robustness gain is (drop B) - (drop A)."""
    import subprocess
    from train.metrics import K
    tmp = tempfile.mkdtemp()
    rels_all = [f"D001_2020/aerial/Z1/IMG_{k}.tif" for k in range(30)]
    sub = rels_all[5:25]
    rng = np.random.default_rng(0)

    def conf_for(n, good):
        c = np.zeros((n, K, K), dtype=np.int64)
        for i in range(n):
            for k in range(K):
                c[i, k, k] = good * 100 + rng.integers(0, 5)
                c[i, k, (k + 1) % K] = (1 - good) * 100 + rng.integers(0, 5)
        return c

    def write(name, rels, good, scale, seed):
        d = os.path.join(tmp, name)
        os.makedirs(d)
        np.savez(os.path.join(d, "eval.npz"), conf=conf_for(len(rels), good), rels=np.array(rels), split_sha="s",
                 nir_scale=scale)
        json.dump({"seed": seed, "nir_scale": scale, "channels": name.split("_s")[0]},
                  open(os.path.join(d, "eval.json"), "w"))
        return d
    dirs = {}
    for arm, g_norm, g_str in (("rgbi", 0.8, 0.5), ("rgbi_nirjit", 0.8, 0.75)):
        for s in (0, 1):
            dirs[(arm, 1.0, s)] = write(f"{arm}_s{s}", rels_all, g_norm, 1.0, s)
            dirs[(arm, 1.6, s)] = write(f"{arm}_s{s}_x1.6", sub, g_str, 1.6, s)
    j = lambda arm, sc: ",".join(dirs[(arm, sc, s)] for s in (0, 1))  # noqa: E731
    out = os.path.join(tmp, "rep")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "nir_stress_report.py"),
                        "--arm", f"rgbi={j('rgbi', 1.0)}", "--arm", f"rgbi_nirjit={j('rgbi_nirjit', 1.0)}",
                        "--stress", f"rgbi@1.6={j('rgbi', 1.6)}", "--stress", f"rgbi_nirjit@1.6={j('rgbi_nirjit', 1.6)}",
                        "--pair", "rgbi:rgbi_nirjit", "--n_boot", "200", "--out", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.load(open(os.path.join(out, "nir_stress.json")))
    assert res["n_images"] == 20
    assert res["arms"]["rgbi"]["x1.6"]["drop"]["delta"] < -0.1 < res["arms"]["rgbi_nirjit"]["x1.6"]["drop"]["delta"]
    g = res["pairs"]["rgbi_nirjit - rgbi x1.6"]["robustness_gain"]
    assert g["delta"] > 0.1 and g["significant"], g
    # a stress eval passed as a normal run is refused
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "nir_stress_report.py"),
                        "--arm", f"rgbi={j('rgbi', 1.6)}", "--stress", f"rgbi@1.6={j('rgbi', 1.6)}", "--out", out],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "nir_scale" in (r.stdout + r.stderr)


def test_hub_patch_id_and_dates_roundtrip():
    import sqlite3
    from datasets.flair_rgb import hub_patch_id, read_aerial_dates
    rel = "D069-2020_AERIAL_RGBI/AF-S1-35/D069-2020_AERIAL_RGBI_AF-S1-35_5-5.tif"
    assert hub_patch_id(rel) == "D069-2020_AF-S1-35_5-5"
    assert hub_patch_id("D001_2020/aerial/Z1_AA/IMG_001000.tif") is None
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dates.gpkg")
        con = sqlite3.connect(path)
        con.execute("create table gpkg_contents (table_name text, data_type text)")
        con.execute("insert into gpkg_contents values ('D069-2020_AERIAL_MTD_DATES', 'features')")
        con.execute("create table 'D069-2020_AERIAL_MTD_DATES' (fid integer, patch_id text, date text, time text)")
        con.execute("insert into 'D069-2020_AERIAL_MTD_DATES' values (1, 'D069-2020_AF-S1-35_5-5', '20200623', '09h')")
        con.commit()
        con.close()
        assert read_aerial_dates(path) == {"D069-2020_AF-S1-35_5-5": "20200623"}


def test_per_domain_table():
    from scripts.train_report import _per_domain
    from train.metrics import K
    rng = np.random.default_rng(0)
    rels = [f"D00{d}_2020/aerial/Z/IMG_{d}{i:03d}.tif" for d in (1, 2) for i in range(12)]
    base = rng.integers(0, 50, (24, K, K)).astype(np.int64)
    arm = base.copy()
    arm[:12, np.arange(K), np.arange(K)] += 200                 # the arm is better on domain 1 only
    dates = {r: "20200601" if "D001" in r else "20200901" for r in rels}
    lines, res = [], {}
    _per_domain(lines, res, "delta_x", base, arm, rels, dates, "A", "B", [], 50)
    rows = {r["domain"]: r for r in res["delta_x_by_domain"]}
    assert set(rows) == {"D001_2020", "D002_2020"} and rows["D001_2020"]["n_images"] == 12
    assert rows["D001_2020"]["delta"] > 0.05 and abs(rows["D002_2020"]["delta"]) < 1e-9
    assert rows["D001_2020"]["median_date"] == "20200601" and "ci95" in rows["D001_2020"]
    assert "delta_x_by_domain_r_vs_day" not in res                # only 2 domains: no correlation claimed
    assert any("Fewer than 5 dated domains" in l for l in lines) and any("D001_2020" in l for l in lines)
    lines, res = [], {}
    _per_domain(lines, res, "k", base[:5], arm[:5], rels[:5], {}, "A", "B", [], 50)
    assert "ci95" not in res["k_by_domain"][0]                    # fewer than 10 images: no CI


def test_radiometry_campaign_effect_and_distance():
    """A domain-wide brightness offset shows up as a between/within ratio >> 1 and as a radiometric distance."""
    from scripts.radiometry_check import class_band_means, radiometric_distance, summarise
    rng = np.random.default_rng(0)
    y = np.zeros((20, 20), dtype=np.int64)
    y[:10] = 3                                                     # impervious: top half; class 7: none
    x = np.zeros((4, 20, 20), dtype=np.uint8)
    x[:, :10] = 100
    assert class_band_means(x, y, [3, 7], min_px=100) == {3: [100.0, 100.0, 100.0, 100.0]}
    per_patch = {}
    for d, offset in (("D001_2020", 0), ("D002_2020", 40), ("D003_2020", 80), ("T001_2021", 160)):
        per_patch[d] = [{3: list(100 + offset + rng.normal(0, 2, 4))} for _ in range(5)]
    s = summarise(per_patch)
    assert min(s[3]["ratio"]) > 5, s[3]["ratio"]                  # campaigns differ far more than patches do
    near = radiometric_distance(s, ["D001_2020", "D002_2020", "D003_2020"], "D002_2020")
    far = radiometric_distance(s, ["D001_2020", "D002_2020", "D003_2020"], "T001_2021")
    assert near < 0.2 < far, (near, far)
    assert radiometric_distance(s, ["D001_2020"], "D999_2020") is None


def test_radiometry_nir_measures_and_permutation():
    """NIR-only distance ignores R, G, B; road NIR/R reads class 3; permutation p is small for a perfect relation."""
    from scripts.radiometry_check import correlate, radiometric_distance, rank, road_nir_r, summarise
    rng = np.random.default_rng(1)
    per_patch = {}
    for d, rgb_off, nir_off in (("D001_2020", 0, 0), ("D002_2020", 10, 10), ("D003_2020", 20, 20),
                                ("T001_2021", 200, 0), ("T002_2021", 0, 200)):
        per_patch[d] = [{3: list(np.r_[[100 + rgb_off] * 3, 100 + nir_off] + rng.normal(0, 1, 4))} for _ in range(4)]
    s = summarise(per_patch)
    tr = ["D001_2020", "D002_2020", "D003_2020"]
    # T001 differs only in R, G, B; T002 only in NIR
    assert radiometric_distance(s, tr, "T001_2021", bands=(3,)) < 2 < radiometric_distance(s, tr, "T002_2021", bands=(3,))
    assert abs(road_nir_r(s, "T002_2021") - 3.0) < 0.05 and road_nir_r(s, "D999_2020") is None
    assert list(rank([3, 1, 2, 2])) == [3, 0, 1.5, 1.5]
    x = np.arange(12.0)
    c = correlate(x, 2 * x + 1, n_perm=2000)
    assert c["pearson"] > 0.999 and c["spearman"] > 0.999 and c["p_pearson"] < 0.01, c
    c0 = correlate(x, rng.permutation(12).astype(float), n_perm=2000)
    assert 0 <= c0["p_spearman"] <= 1


def test_shannon_from_confusions():
    """H from class shares: one class = 0, k equal classes = ln k; truth = row sums, prediction = column sums."""
    from scripts.shannon_check import paired_mae_delta, shannon, true_pred_h
    assert abs(shannon(np.array([5, 0, 0]))) < 1e-12
    assert abs(shannon(np.array([3, 3, 3, 3])) - np.log(4)) < 1e-12
    conf = np.zeros((1, 3, 3), dtype=np.int64)
    conf[0, 0, 0], conf[0, 1, 0] = 50, 50          # truth: classes 0 and 1 half/half; prediction: all class 0
    ht, hp = true_pred_h(conf)
    assert abs(ht[0] - np.log(2)) < 1e-12 and abs(hp[0]) < 1e-12
    a, b = np.full(200, 0.3), np.full(200, 0.1)
    d = paired_mae_delta(a, b, n_boot=200)
    assert abs(d["delta"] + 0.2) < 1e-12 and d["significant"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} training tests passed")
