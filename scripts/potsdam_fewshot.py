"""Few-shot fine-tuning on ISPRS Potsdam: start from a FLAIR-trained run, train briefly on k labelled pieces from the
official TRAINING tiles, then score on the 14 official TEST tiles.

    python scripts/potsdam_fewshot.py --init_run ~/srp_phase3/outputs/long/train/runs/rgbi_s0 --data ~/potsdam_20cm \
        --k 5 --rep 0 --out outputs/potsdam/fewshot/rgbi_k5_r0 [--steps 300]

  * A "shot" is one --tile x --tile piece (500 px at 20 cm = 100 m x 100 m, the size of one FLAIR patch) with at least
    half of its pixels in a scored class. The k shots of repetition r are the first k of a fixed random order
    (datasets/potsdam.shot_order), so k = 1 is part of k = 5, and the RGB and RGB+NIR runs of one repetition get the
    same shots, the same augmentations and the same prompts (paired).
  * Targets: Potsdam labels mapped to FLAIR ids (datasets/potsdam.POTSDAM_TO_OURS); car and clutter are ignored.
  * Same trainable parts, loss and learning-rate rules as scripts/train_sam3.py; fresh optimizer, warm-up + cosine
    over --steps. Writes config.json, train_log.jsonl, final.pt, then eval.npz / eval.json on the test tiles.
  * --init_base rgb|rgbi instead of --init_run starts from SAM 3 without FLAIR training (does FLAIR help?).
Exit 3 = out of GPU memory.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from datasets.potsdam import TEST_TILES, TRAIN_TILES, shot_order, tiles_of, to_ours  # noqa: E402
from train.data import CHANNELS, PATCH_CHANNELS, adapter_index, augment, sample_prompts  # noqa: E402
from train.sam3_rgbi import CLASSES, PATCH_EMBED, build, load_trainable, normalise, trainable_state  # noqa: E402

MIN_LABELLED = 0.5


def candidate_shots(data_dir, size):
    """All training pieces with >= MIN_LABELLED of their pixels in a scored class, in a fixed order."""
    out = []
    for t in TRAIN_TILES:
        y = np.load(os.path.join(data_dir, f"{t}.npz"))["y"]
        for r, c in tiles_of(*y.shape, size):
            piece = y[r:r + size, c:c + size]
            if ((piece >= 1) & (piece <= 4)).mean() >= MIN_LABELLED:
                out.append((t, r, c))
    return out


def load_shots(data_dir, shots, size, channels):
    xs, ys = [], []
    for t, r, c in shots:
        z = np.load(os.path.join(data_dir, f"{t}.npz"))
        xs.append(z["x"][:CHANNELS[channels], r:r + size, c:c + size])
        ys.append(to_ours(z["y"][r:r + size, c:c + size]))
    return xs, ys


def batch_items(xs, ys, rep, start, n, n_prompts):
    """Items start..start+n-1 of the run: deterministic in (rep, item), independent of the model."""
    bx, bc, bt, bv = [], [], [], []
    for k in range(start, start + n):
        rng = np.random.default_rng([rep, 7, k])
        i = int(rng.integers(len(xs)))
        x, y = augment(xs[i], ys[i], rng)
        cls = sample_prompts(y, n_prompts, rng)
        bx.append(torch.from_numpy(x))
        bc.append(torch.from_numpy(cls))
        bt.append(torch.from_numpy(np.stack([(y == CLASSES[j]) for j in cls]).astype(np.float32)))
        bv.append(torch.from_numpy(y > 0))
    return torch.stack(bx), torch.stack(bc), torch.stack(bt), torch.stack(bv)


def main():
    from scripts.potsdam_eval import evaluate, save_eval
    from scripts.train_sam3 import ADAPTER_LR_SCALE, lr_at, pick_device, seg_loss
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--init_run", help="FLAIR-trained run (config.json + final.pt)")
    g.add_argument("--init_base", choices=["rgb", "rgbi"], help="start from SAM 3 without FLAIR training")
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--tile", type=int, default=500)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "eval.json")):
        print(f"  {a.out}: already done")
        return
    dev = pick_device(a.device)
    amp = dev == "cuda"
    if a.init_run:
        with open(os.path.join(a.init_run, "config.json")) as fh:
            base = json.load(fh)
        model, channels, lora_rank, seed = base["model"], base["channels"], base["lora_rank"], base["seed"]
    else:
        model, channels, lora_rank, seed = "sam3", a.init_base, 16, a.rep
    with open(os.path.join(a.data, "manifest.json")) as fh:
        man = json.load(fh)
    cands = candidate_shots(a.data, a.tile)
    if a.k > len(cands):
        sys.exit(f"ERROR: k = {a.k} but only {len(cands)} candidate pieces")
    shots = [cands[i] for i in shot_order(len(cands), a.rep)[:a.k]]
    cfg = {"model": model, "channels": channels, "lora_rank": lora_rank, "seed": seed,
           "init": os.path.basename(os.path.normpath(a.init_run)) if a.init_run else f"sam3_base_{a.init_base}",
           "k": a.k, "rep": a.rep, "steps": a.steps, "effective_batch": a.batch * a.accum, "lr": a.lr,
           "prompts": a.prompts, "tile_px": a.tile, "resolution_cm": man["resolution_cm"],
           "shots": [list(s) for s in shots], "n_candidates": len(cands)}
    final = os.path.join(a.out, "final.pt")

    net = build(model, PATCH_CHANNELS[channels], lora_rank, seed=seed, adapter=adapter_index(channels),
                input_channels=CHANNELS[channels])
    if a.init_run:
        load_trainable(net, torch.load(os.path.join(a.init_run, "final.pt"), map_location="cpu")["trainable"])
    net = net.to(dev)
    if not os.path.exists(final):
        print(f"  k = {a.k}, rep {a.rep}: shots {shots}  |  init {cfg['init']}  |  {channels}", flush=True)
        xs, ys = load_shots(a.data, shots, a.tile, channels)
        net.enable_checkpointing()
        net.train()
        trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        groups = [{"params": [p for n, p in trainable if PATCH_EMBED in n], "lr_scale": 0.1},
                  {"params": [p for n, p in trainable if n.startswith("ndvi_adapter.")], "lr_scale": ADAPTER_LR_SCALE},
                  {"params": [p for n, p in trainable if PATCH_EMBED not in n and not n.startswith("ndvi_adapter.")],
                   "lr_scale": 1.0}]
        opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=a.lr, weight_decay=1e-4)
        warmup = max(1, min(200, a.steps // 10))
        log = open(os.path.join(a.out, "train_log.jsonl"), "w")
        t0, item = time.time(), 0
        try:
            for step in range(a.steps):
                losses = []
                for _ in range(a.accum):
                    x, cls, target, valid = batch_items(xs, ys, a.rep, item, a.batch, a.prompts)
                    item += a.batch
                    x, cls, target, valid = normalise(x.to(dev)), cls.to(dev), target.to(dev), valid.to(dev)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                        logits = net(x, cls)
                    logits = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
                    loss = seg_loss(logits, target, valid)
                    (loss / a.accum).backward()
                    losses.append(loss.item())
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, a.steps, a.lr, warmup) * g["lr_scale"]
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if (step + 1) % 20 == 0 or step + 1 == a.steps:
                    rec = {"step": step + 1, "loss": float(np.mean(losses)), "s_per_step": (time.time() - t0) / (step + 1)}
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(f"  step {step + 1}/{a.steps}  loss {rec['loss']:.4f}  {rec['s_per_step']:.2f} s/step", flush=True)
        except torch.cuda.OutOfMemoryError:
            print("OUT OF GPU MEMORY; exit 3")
            sys.exit(3)
        torch.save({"trainable": trainable_state(net), "config": cfg}, final)
        with open(os.path.join(a.out, "config.json"), "w") as fh:
            json.dump(cfg, fh, indent=1)
    else:
        load_trainable(net, torch.load(final, map_location="cpu")["trainable"])
    net.eval()
    try:
        confs, ids, corners = evaluate(net, channels, a.data, TEST_TILES, a.tile, dev)
    except torch.cuda.OutOfMemoryError:
        print("OUT OF GPU MEMORY during evaluation; exit 3")
        sys.exit(3)
    save_eval(a.out, confs, ids, corners, {"run": os.path.basename(os.path.normpath(a.out)), "channels": channels,
                                           "seed": seed, "init": cfg["init"], "resolution_cm": man["resolution_cm"],
                                           "tile_px": a.tile, "few_shot_k": a.k, "rep": a.rep, "steps": a.steps,
                                           "is_measurement": model != "tiny"})


if __name__ == "__main__":
    main()
