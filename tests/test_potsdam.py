"""Potsdam pipeline tests: no data, no GPU, no weights (TinySeg stands in for SAM 3)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from datasets.potsdam import (COLOURS, OURS_TO_POTSDAM, POTSDAM_TO_OURS, TEST_TILES, TRAIN_TILES, confusion,  # noqa: E402
                              decode_label, downsample_image, downsample_label, find_tile_files, iou_per_class,
                              match_bands, shot_order, tiles_of, to_ours, to_potsdam)


def test_split_is_the_benchmark_split():
    assert len(TRAIN_TILES) == 24 and len(TEST_TILES) == 14 and not set(TRAIN_TILES) & set(TEST_TILES)


def test_decode_label_and_unknown_colours():
    rgb = np.zeros((3, 2, 3), dtype=np.uint8)
    for j, ((r, g, b), k) in enumerate(list(COLOURS.items())[:3]):
        rgb[:, 0, j] = (r, g, b)
    rgb[:, 1, :] = (10, 20, 30)                                    # not in the legend
    y, unknown, approx = decode_label(rgb)
    assert list(y[0]) == [1, 2, 3] and (y[1] == 0).all() and abs(unknown - 0.5) < 1e-12 and approx == 0
    rgb[:, 1, 0] = (9, 222, 221)                                   # noisy cyan -> low vegetation (3)
    rgb[:, 1, 1] = (225, 227, 227)                                 # noisy white -> impervious (1)
    y, unknown, approx = decode_label(rgb, tol=64)
    assert list(y[1]) == [3, 1, 0] and abs(unknown - 1 / 6) < 1e-12 and abs(approx - 2 / 6) < 1e-12


def test_downsampling():
    x = np.arange(16, dtype=np.uint8).reshape(1, 4, 4)
    assert downsample_image(x, 2)[0, 0, 0] == round((0 + 1 + 4 + 5) / 4)
    y = np.array([[1, 1, 2, 2], [1, 4, 2, 3], [5, 5, 6, 6], [5, 0, 6, 6]], dtype=np.uint8)
    assert downsample_label(y, 2).tolist() == [[1, 2], [5, 6]]
    assert tiles_of(1500, 1500, 500) == [(r, c) for r in (0, 500, 1000) for c in (0, 500, 1000)]


def test_class_mappings_are_complete_and_consistent():
    assert set(OURS_TO_POTSDAM) == set(range(1, 13)) and set(POTSDAM_TO_OURS) == set(range(1, 7))
    # a few-shot target, once predicted, maps back onto its own Potsdam class
    for p, ours in POTSDAM_TO_OURS.items():
        if ours:
            assert OURS_TO_POTSDAM[ours] == p
    assert to_potsdam(np.array([6, 7, 8])).tolist() == [4, 4, 4] and to_ours(np.array([5, 6])).tolist() == [0, 0]


def test_confusion_ignores_car_and_clutter_and_counts_other_as_error():
    gt = np.array([1, 2, 3, 4, 5, 6, 1])
    pred = np.array([3, 1, 10, 7, 1, 1, 5])                      # last: water (other) on impervious
    c = confusion(pred, gt)
    assert c.sum() == 5 and c[0, 0] == 1 and c[0, 4] == 1
    iou = iou_per_class(c)
    assert abs(iou[0] - 0.5) < 1e-12 and iou[1:].tolist() == [1.0, 1.0, 1.0]


def test_band_matching_moves_only_the_chosen_bands():
    rng = np.random.default_rng(3)
    x = rng.integers(40, 120, (4, 64, 64)).astype(np.uint8)
    src = {"mean": [float(v) for v in x.reshape(4, -1).mean(1)], "std": [float(v) for v in x.reshape(4, -1).std(1)]}
    dst = {"mean": [100.0, 110.0, 90.0, 150.0], "std": [20.0, 20.0, 20.0, 30.0]}
    y = match_bands(x, src, dst, "nir")
    assert (y[:3] == x[:3]).all() and abs(y[3].mean() - 150) < 1 and abs(y[3].std() - 30) < 1
    z = match_bands(x, src, dst, "all")
    assert all(abs(z[b].mean() - dst["mean"][b]) < 1 for b in range(4)) and z.dtype == np.uint8
    assert (match_bands(x[:3], src, dst, "nir") == x[:3]).all()          # RGB input: nothing to match


def test_shot_order_is_nested_and_fixed():
    a, b = shot_order(50, 0), shot_order(50, 0)
    assert (a == b).all() and sorted(a) == list(range(50)) and not (shot_order(50, 1) == a).all()


def test_find_files_and_prepare_end_to_end():
    try:
        import tifffile
    except ImportError:
        print("  (tifffile missing: prepare test skipped)")
        return
    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "raw")
        os.makedirs(os.path.join(raw, "imgs"))
        os.makedirs(os.path.join(raw, "labs"))
        rng = np.random.default_rng(0)
        for t in TRAIN_TILES + TEST_TILES:
            lab = np.zeros((16, 16), dtype=np.uint8)
            lab[:8] = 1
            lab[8:] = 4                                             # impervious top, trees bottom
            x = rng.integers(60, 120, (4, 16, 16)).astype(np.uint8)
            x[3, 8:] = 220                                          # trees: bright NIR
            x[3, :8] = 60
            col = {1: (255, 255, 255), 4: (0, 255, 0)}
            rgb = np.stack([np.vectorize(lambda v, i=i: col[v][i])(lab) for i in range(3)]).astype(np.uint8)
            tifffile.imwrite(os.path.join(raw, "imgs", f"top_potsdam_{t}_RGBIR.tif"), np.transpose(x, (1, 2, 0)))
            tifffile.imwrite(os.path.join(raw, "labs", f"top_potsdam_{t}_label.tif"), np.transpose(rgb, (1, 2, 0)))
            tifffile.imwrite(os.path.join(raw, "labs", f"top_potsdam_{t}_label_noBoundary.tif"),
                             np.transpose(rgb, (1, 2, 0)))
        assert len(find_tile_files(raw)) == 38
        out = os.path.join(d, "prep")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "potsdam_prepare.py"), "--raw", raw,
                            "--factor", "2", "--out", out], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        man = json.load(open(os.path.join(out, "manifest.json")))
        assert man["resolution_cm"] == 10 and len(man["tiles"]) == 38
        z = np.load(os.path.join(out, f"{TEST_TILES[0]}.npz"))
        assert z["x"].shape == (4, 8, 8) and z["y"].tolist()[0] == [1] * 8 and z["y"].tolist()[7] == [4] * 8
        # a swapped band order (NIR not in channel 3) must stop the preparation
        for t in TRAIN_TILES + TEST_TILES:
            p = os.path.join(raw, "imgs", f"top_potsdam_{t}_RGBIR.tif")
            x = np.transpose(tifffile.imread(p), (2, 0, 1))
            tifffile.imwrite(p, np.transpose(x[[3, 1, 2, 0]], (1, 2, 0)))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "potsdam_prepare.py"), "--raw", raw,
                            "--factor", "2", "--out", os.path.join(d, "prep2")], capture_output=True, text=True)
        assert r.returncode != 0 and "NIR" in (r.stdout + r.stderr)


def test_evaluate_and_fewshot_batches_with_tiny_model():
    import torch
    from scripts.potsdam_eval import evaluate
    from scripts.potsdam_fewshot import batch_items
    from train.sam3_rgbi import build
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(1)
        np.savez(os.path.join(d, "2_13.npz"), x=rng.integers(0, 255, (4, 20, 20)).astype(np.uint8),
                 y=rng.integers(0, 7, (20, 20)).astype(np.uint8))
        net = build("tiny", 4, 4).eval()
        confs, ids, corners = evaluate(net, "rgbi", d, ["2_13"], 10, "cpu")
        assert confs.shape == (4, 4, 5) and list(ids) == ["2_13"] * 4 and corners.tolist()[1] == [0, 10]
        xs = [rng.integers(0, 255, (4, 10, 10)).astype(np.uint8)]
        ys = [to_ours(rng.integers(0, 7, (10, 10)).astype(np.uint8))]
        a = batch_items(xs, ys, rep=0, start=0, n=2, n_prompts=3)
        b = batch_items(xs, ys, rep=0, start=0, n=2, n_prompts=3)
        assert all(torch.equal(u, v) for u, v in zip(a, b))           # deterministic: arms see the same data
        assert a[0].shape == (2, 4, 10, 10) and a[2].shape == (2, 3, 10, 10) and a[3].dtype == torch.bool


def test_report_on_synthetic_runs():
    from scripts.potsdam_eval import save_eval
    rng = np.random.default_rng(2)
    tiles = np.repeat(np.array(TRAIN_TILES + TEST_TILES), 2)
    corners = np.zeros((len(tiles), 2), dtype=int)
    with tempfile.TemporaryDirectory() as d:
        for ch in ("rgb", "rgbi"):
            out = os.path.join(d, "zs", f"{ch}_s0")
            os.makedirs(out)
            save_eval(out, rng.integers(0, 50, (len(tiles), 4, 5)), tiles, corners,
                      {"channels": ch, "seed": 0, "resolution_cm": 20, "few_shot_k": 0})
            for k in (1, 5):
                for r in (0, 1):
                    out = os.path.join(d, "fs", f"{ch}_k{k}_r{r}")
                    os.makedirs(out)
                    m = np.isin(tiles, TEST_TILES)
                    save_eval(out, rng.integers(0, 50, (int(m.sum()), 4, 5)), tiles[m], corners[m],
                              {"channels": ch, "seed": 0, "init": f"{ch}_s0", "resolution_cm": 20, "few_shot_k": k,
                               "rep": r})
        for r in (0, 1):                                            # plain SAM 3 start, k = 5 only
            out = os.path.join(d, "fs", f"base_rgbi_k5_r{r}")
            os.makedirs(out)
            m = np.isin(tiles, TEST_TILES)
            save_eval(out, rng.integers(0, 50, (int(m.sum()), 4, 5)), tiles[m], corners[m],
                      {"channels": "rgbi", "seed": 0, "init": "sam3_base_rgbi", "resolution_cm": 20, "few_shot_k": 5,
                       "rep": r})
        out = os.path.join(d, "zs", "rgbi_s0_match_nir")                  # a band-matched zero-shot run
        os.makedirs(out)
        save_eval(out, rng.integers(0, 50, (len(tiles), 4, 5)), tiles, corners,
                  {"channels": "rgbi", "seed": 0, "resolution_cm": 20, "few_shot_k": 0, "band_match": "nir"})
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "potsdam_report.py"), "--zeroshot",
                            os.path.join(d, "zs"), "--fewshot", os.path.join(d, "fs"), "--out", os.path.join(d, "rep")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        txt = open(os.path.join(d, "rep", "potsdam_report.md")).read()
        assert "Zero-shot" in txt and "k = 5 (2 repetitions)" in txt and "rgbi_s0" in txt
        assert "Per-class IoU after few-shot" in txt and "sam3_base_rgbi − rgbi_s0" in txt
        rep = json.load(open(os.path.join(d, "rep", "potsdam_report.json")))
        assert "delta_sam3_base_rgbi_minus_rgbi_s0_k5" in rep["fewshot"] and "rgbi_s0_k1" in rep["fewshot_iou"]
        mm = rep["zeroshot_matched"]["20cm_rgbi_s0_nir"]
        assert "delta_vs_rgbi_unmatched" in mm and "delta_vs_rgb_unmatched" in mm and "label-free band matching" in txt
        assert rep["zeroshot"]["20cm_rgbi_s0"]["test"] != mm["test"]           # matched run did not overwrite the plain one


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} potsdam tests passed")
