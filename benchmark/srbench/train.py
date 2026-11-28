"""python -m srbench.train --model segresnet --seed 42 --out <run dir> ...

Region-based (WT/TC/ET sigmoid) training with Dice+BCE, AdamW, warmup+cosine, bf16 autocast.
Resumable from <out>/last.pt. Model selection on the VAL split only (test is never touched here).
Writes: RUN.json, log.jsonl, best.pt, last.pt, val_metrics.csv, val_summary.json, DONE.
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import REGIONS
from .data import PatchDataset, VolumeDataset, seg_to_regions
from .losses import LOSSES, Loss, n_outputs, to_prob
from .metrics import region_metrics
from .models import build_model, n_params

STOP = {"flag": False}


def _sigterm(*_):
    STOP["flag"] = True


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def lr_lambda(warmup, total):
    def f(it):
        if it < warmup:
            return (it + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - warmup) / max(1, total - warmup))))
    return f


@torch.no_grad()
def evaluate(model, cache, ids, patch, device, sw_batch=4, overlap=0.5, csv_path=None, loss_name="dicece"):
    from monai.inferers import sliding_window_inference

    model.eval()
    rows = []
    for cid, x, y in DataLoader(VolumeDataset(cache, ids), batch_size=None, num_workers=2):
        x = x[None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = sliding_window_inference(x, patch, sw_batch, model, overlap=overlap, mode="gaussian")
        pred = (to_prob(logits, loss_name)[0] > 0.5).cpu().numpy()
        rows.append({"case": cid, **region_metrics(pred, seg_to_regions(y.numpy()))})
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summ = {}
    for r in REGIONS:
        for m in ("Dice", "HD95"):
            v = np.array([row[f"{m}_{r}"] for row in rows])
            summ[f"{m}_{r}"] = float(v.mean())
    summ["Dice_mean"] = float(np.mean([summ[f"Dice_{r}"] for r in REGIONS]))
    summ["n"] = len(rows)
    model.train()
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["segresnet", "swinunetr"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--iters", type=int, default=250, help="iterations per epoch")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--dropout", type=float, default=0.1, help="kept >0 so MC-dropout is possible in Phase 2")
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-max", type=int, default=0, help="limit #val cases during training (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--loss", default="dicece", choices=LOSSES, help="Phase 2: training objective (srbench.losses)")
    ap.add_argument("--moddrop", type=float, default=0.0, help="Phase 2 (T5): modality-dropout probability")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"[skip] {out} DONE")
        return
    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGUSR1, _sigterm)
    seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    split = json.loads(Path(a.split).read_text())
    val_ids = split["val"][: a.val_max] if a.val_max else split["val"]
    patch = (a.patch,) * 3
    model = build_model(a.model, a.dropout, out_channels=n_outputs(a.loss)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * a.iters
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup_epochs * a.iters, total))
    if a.loss == "dicece":  # identical to Phase 1
        from monai.losses import DiceCELoss
        loss_fn = DiceCELoss(sigmoid=True, batch=True, smooth_nr=1e-5, smooth_dr=1e-5)
    else:
        loss_fn = Loss(a.loss)

    start_epoch, best = 0, -1.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"], ck["best"]
        print(f"[resume] epoch {start_epoch} best {best:.4f}", flush=True)

    run_info = {"args": vars(a), "host": platform.node(), "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0), "params": n_params(model),
                "n_train": len(split["train"]), "n_val": len(split["val"]),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "started": time.strftime("%F %T")}
    (out / "RUN.json").write_text(json.dumps(run_info, indent=1))
    print("[run]", json.dumps(run_info), flush=True)

    ds = PatchDataset(a.cache, split["train"], patch, length=a.iters * a.batch, moddrop=a.moddrop)
    log = open(out / "log.jsonl", "a")
    for epoch in range(start_epoch, a.epochs):
        torch.manual_seed(a.seed * 100003 + epoch)  # distinct, reproducible worker seeds per epoch
        dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=False)
        t0, losses = time.time(), []
        if hasattr(loss_fn, "set_epoch"):
            loss_fn.set_epoch(epoch)
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        rec = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
               "sec": round(time.time() - t0, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            v = evaluate(model, a.cache, val_ids, patch, device, loss_name=a.loss)
            rec["val"] = v
            if v["Dice_mean"] > best:
                best = v["Dice_mean"]
                torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val": v, "args": vars(a)}, out / "best.pt")
                rec["best"] = True
        log.write(json.dumps(rec) + "\n"); log.flush()
        print("[epoch]", json.dumps(rec), flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "best": best}, out / "last.pt.tmp")
        os.replace(out / "last.pt.tmp", out / "last.pt")
        if STOP["flag"]:
            print("[stop] signal received, checkpoint saved; resubmit to resume", flush=True)
            return

    if not a.no_final_eval:
        ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        summ = evaluate(model, a.cache, val_ids, patch, device, csv_path=out / "val_metrics.csv", loss_name=a.loss)
        summ["best_epoch"] = ck["epoch"]
        (out / "val_summary.json").write_text(json.dumps(summ, indent=1))
        print("[final-val]", json.dumps(summ), flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
