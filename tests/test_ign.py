"""Data-free, GPU-free tests for the IGN-model evaluation (scripts/eval_ign.py, scripts/compare_ign.py).

    python tests/test_ign.py
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from datasets.flair_rgb import HUB_TO_FLAIR1  # noqa: E402
from scripts.eval_ign import (COSIA_FOR_FLAIR, IGN_MODELS, ign_input, outside_choice, remap_state_dict,  # noqa: E402
                              restricted_pred)


def test_class_mapping_is_the_inverse_of_the_label_remap():
    assert len(COSIA_FOR_FLAIR) == 12 and len(set(COSIA_FOR_FLAIR)) == 12
    for flair_id, cosia in enumerate(COSIA_FOR_FLAIR, start=1):
        assert HUB_TO_FLAIR1[cosia] == flair_id, (flair_id, cosia)
    # greenhouse (1), swimming pool (2), snow (7) and the 4 untrained outputs are not choosable
    assert not {1, 2, 7, 15, 16, 17, 18} & set(COSIA_FOR_FLAIR)


def test_restricted_prediction_ignores_other_outputs():
    logits = torch.zeros(1, 19, 2, 2)
    logits[0, 2] = 10.0                       # swimming pool would win the 19-way argmax everywhere
    logits[0, 13, 0, 0] = 5.0                 # coniferous (COSIA 13) -> FLAIR 6 at pixel (0, 0)
    logits[0, 12, 1, 1] = 5.0                 # deciduous (COSIA 12) -> FLAIR 7 at pixel (1, 1)
    pred = restricted_pred(logits)[0]
    assert pred[0, 0] == 6 and pred[1, 1] == 7
    assert ((pred >= 1) & (pred <= 12)).all()
    assert outside_choice(logits).all(), "the unrestricted argmax (swimming pool) is outside 1-12"
    logits[0, 2] = -10.0
    logits[0, 13] = 20.0
    assert not outside_choice(logits).any()


def test_input_bands_and_normalisation():
    x = torch.zeros(1, 4, 2, 2, dtype=torch.uint8)
    for c, v in enumerate((10, 20, 30, 40)):          # R, G, B, NIR
        x[:, c] = v
    irg = ign_input(x, IGN_MODELS["irg"])
    s = IGN_MODELS["irg"]
    expect = [(40 - s["means"][0]) / s["stds"][0], (10 - s["means"][1]) / s["stds"][1], (20 - s["means"][2]) / s["stds"][2]]
    assert torch.allclose(irg[0, :, 0, 0], torch.tensor(expect)), "IRG model reads NIR, R, G"
    rgb = ign_input(x, IGN_MODELS["rgb"])
    s = IGN_MODELS["rgb"]
    expect = [(v - m) / d for v, m, d in zip((10, 20, 30), s["means"], s["stds"])]
    assert torch.allclose(rgb[0, :, 0, 0], torch.tensor(expect)), "RGB model reads R, G, B"


def test_state_dict_remap_is_strict():
    sd = {"model.encoders.AERIAL_RGBI.seg_model.model.patch_embed.proj.weight": torch.zeros(1),
          "model.main_decoders.AERIAL_LABEL-COSIA.seg_model.decoder.psp.x": torch.zeros(1),
          "model.main_decoders.AERIAL_LABEL-COSIA.seg_model.segmentation_head.0.bias": torch.zeros(1),
          "criterion.AERIAL_LABEL-COSIA.weight": torch.zeros(1),
          "model.fusion_handler.conv_f.0.weight": torch.zeros(1)}
    out = remap_state_dict(sd)
    assert set(out) == {"encoder.model.patch_embed.proj.weight", "decoder.psp.x", "segmentation_head.0.bias"}
    sd["model.aux_decoders.something.weight"] = torch.zeros(1)
    try:
        remap_state_dict(sd)
        raise AssertionError("an unknown checkpoint key must be refused")
    except RuntimeError:
        pass


def test_compare_refuses_different_test_images():
    tmp = tempfile.mkdtemp()
    k = 12
    conf = np.zeros((3, k, k), dtype=np.int64)
    conf[:, np.arange(k), np.arange(k)] = 5
    for name, rels in (("a", ["x", "y", "z"]), ("b", ["x", "y", "z"]), ("c", ["x", "z", "y"])):
        os.makedirs(os.path.join(tmp, name))
        np.savez(os.path.join(tmp, name, "eval.npz"), conf=conf, done=np.ones(3, bool), split_sha="s",
                 rels=np.array(rels))
    cmd = [sys.executable, "scripts/compare_ign.py", "--model", f"A={tmp}/a", "--model", f"B={tmp}/b",
           "--pair", "A:B", "--n_boot", "20", "--out", os.path.join(tmp, "cmp")]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.load(open(os.path.join(tmp, "cmp.json")))
    assert abs(res["pairs"]["B - A"]["delta"]) < 1e-12
    r = subprocess.run(cmd[:6] + ["--model", f"C={tmp}/c", "--out", os.path.join(tmp, "cmp2")], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "different" in (r.stdout + r.stderr), "different image order must be refused"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("IGN evaluation tests passed")
