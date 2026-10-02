# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The training loop of one seed: the detector initialised from the COCO-pretrained RF-DETR-Seg Small checkpoint,
AdamW with the parameter groups and schedule of ``optim``, the batch augmentation on the GPU (``data.augment``), bf16
autocast, gradient accumulation to an effective batch of 16, the weight EMA (``ema``), validation mask AP of the live
and averaged weights every ``eval_every`` epochs, and the checkpoints: checkpoint_best_{regular,ema}.pth,
checkpoint_best_total.pth (the better of the two), and checkpoint_last.pth. Distributed data parallel when launched
with torchrun."""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data import BatchAugmentation, CocoInstances, collate
from ..evaluation import evaluate
from ..models import ARCHS, build_criterion, build_detector, load_pretrained
from .ema import EMA
from .optim import CLIP, LR, WEIGHT_DECAY, lr_factor, param_groups

PRETRAINED_URL = "https://storage.googleapis.com/rfdetr/rf-detr-seg-s-ft.pth"


@dataclass
class TrainConfig:
    data: str                        # dataset root with train/ and valid/ (COCO format)
    arch: str                        # baseline, coref (DGC) or coref_hr
    out: str                         # output directory
    seed: int = 17
    epochs: int = 20
    batch_size: int = 4              # per GPU
    grad_accum: int = 0              # 0: reach an effective batch of 16
    eval_every: int = 2
    workers: int = 4
    pretrained: str = "weights/rf-detr-seg-small.pt"
    bf16: bool = True


def train(cfg: TrainConfig) -> dict:
    """Train one seed; returns the best validation mask AP of the live ("regular") and averaged ("ema") weights."""
    dist = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if dist:
        torch.distributed.init_process_group("nccl")
        rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accum = cfg.grad_accum or max(1, 16 // (cfg.batch_size * world))
    seed = cfg.seed + rank
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (lambda m: print(m, flush=True)) if rank == 0 else (lambda m: None)

    frame = ARCHS[cfg.arch]["frame"]
    train_ds = CocoInstances(Path(cfg.data) / "train", frame, train=True)
    valid_ds = CocoInstances(Path(cfg.data) / "valid", frame, train=False)
    C = train_ds.num_classes
    model = build_detector(cfg.arch, C).to(device)
    pre = Path(cfg.pretrained)
    if not pre.exists():
        import urllib.request
        pre.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading the RF-DETR-Seg Small checkpoint to {pre}")
        urllib.request.urlretrieve(PRETRAINED_URL, pre)
    log(json.dumps(load_pretrained(model, str(pre)), default=str)[:400])
    criterion = build_criterion(C).to(device)
    augment = BatchAugmentation().to(device)
    ema = EMA(model)
    ddp = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if dist else model

    # the train set is padded to a multiple of the global batch with fixed random duplicates (seed 0)
    n = len(train_ds)
    gb = cfg.batch_size * world * accum
    pad = (-n) % gb
    extra = torch.randint(0, n, (pad,), generator=torch.Generator().manual_seed(0)).tolist()
    indices = list(range(n)) + extra
    steps_per_epoch = len(indices) // gb
    total = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(param_groups(model), lr=LR, weight_decay=WEIGHT_DECAY,
                            fused=device.type == "cuda")
    base = [g["lr"] for g in opt.param_groups]
    bf16 = cfg.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    log(f"{cfg.arch} on {cfg.data}: {n} train images, C={C}, frame {frame}, global batch {gb} "
        f"({cfg.batch_size} x {world} GPU x {accum}), {total} steps, bf16 {bf16}")

    best = {"regular": -1.0, "ema": -1.0}
    step = 0
    for epoch in range(cfg.epochs):
        ddp.train()
        g = torch.Generator().manual_seed(cfg.seed + epoch)
        order = [indices[i] for i in torch.randperm(len(indices), generator=g).tolist()][rank::world]
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_ds, order), batch_size=cfg.batch_size,
                                             shuffle=False, num_workers=cfg.workers, collate_fn=collate,
                                             pin_memory=True, drop_last=True,
                                             worker_init_fn=lambda w: random.seed(seed * 100003 + w + 1000 * epoch))
        t0 = time.time()
        for it, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            images, targets = augment(images, targets)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                outputs = ddp(images)
                losses = criterion(outputs, targets)
                wd = criterion.weight_dict
                loss = sum(losses[k] * wd[k] for k in losses if k in wd)
            (loss / accum).backward()
            if (it + 1) % accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            f = lr_factor(step, total)
            for grp, b in zip(opt.param_groups, base):
                grp["lr"] = b * f
            opt.step()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            step += 1
            if step % 50 == 0:
                log(f"epoch {epoch + 1} step {step}/{total} loss {float(loss):.4f} lr {base[-1] * f:.2e} "
                    f"({(time.time() - t0) / (it + 1):.2f} s/it)")
        ema.update(model)                                          # one more EMA update at the end of every epoch
        if rank == 0 and ((epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs):
            for kind, net in (("regular", model), ("ema", ema.module)):
                ap_v = validate(net, valid_ds, device)
                log(f"epoch {epoch + 1}: {kind} valid mask AP {ap_v:.2f}")
                if ap_v > best[kind]:
                    best[kind] = ap_v
                    save(out / f"checkpoint_best_{kind}.pth", net, cfg, train_ds, epoch + 1, ap_v)
            winner = "ema" if best["ema"] > best["regular"] else "regular"
            shutil.copyfile(out / f"checkpoint_best_{winner}.pth", out / "checkpoint_best_total.pth")
        if dist:
            torch.distributed.barrier()
    if rank == 0:
        save(out / "checkpoint_last.pth", model, cfg, train_ds, cfg.epochs, None)
        (out / "best.json").write_text(json.dumps(best, indent=1) + "\n")
    return best


@torch.no_grad()
def validate(model, ds: CocoInstances, device, num_select: int = 50) -> float:
    """Mask AP of the detector alone on the validation images at their capped size, decoded as in the paper."""
    import torch.nn.functional as F
    from pycocotools import mask as mu
    model.eval()
    if not hasattr(ds, "_gt_file"):                     # ground truth at the capped size, built once
        ds._gt_file = Path(os.environ.get("TMPDIR", "/tmp")) / f"coref_val_gt_{os.getpid()}.json"
        ds._gt_file.write_text(json.dumps(_capped_gt(ds)))
    C, cat_ids = ds.num_classes, [c["id"] for c in ds.categories]
    results = []
    for i in range(len(ds)):
        img, _ = ds[i]
        H, W = ds.capped_size(i)
        out = model(img[None].to(device))
        prob = out["pred_logits"].sigmoid()[0]
        vals, idx = torch.topk(prob.flatten(), num_select)
        keep = vals > 0.001
        vals, idx = vals[keep], idx[keep]
        q, lab = idx // prob.shape[1], idx % prob.shape[1]
        z = F.interpolate(out["pred_masks"][0][q].float()[:, None], size=(H, W), mode="bilinear",
                          align_corners=False)[:, 0]
        for j in range(len(vals)):
            if int(lab[j]) >= C:
                continue
            rle = mu.encode(np.asfortranarray((z[j] > 0).cpu().numpy().astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            results.append({"image_id": ds.images[i]["id"], "category_id": cat_ids[int(lab[j])],
                            "segmentation": rle, "score": float(vals[j]), "bbox": list(mu.toBbox(rle))})
    return evaluate(ds._gt_file, results)["AP"] if results else 0.0


def _capped_gt(ds: CocoInstances) -> dict:
    from pycocotools import mask as mu
    images, anns, k = [], [], 0
    for i, info in enumerate(ds.images):
        H, W = ds.capped_size(i)
        images.append({**info, "width": W, "height": H})
        _, _, masks, labels, _ = ds._load(i)
        for m, l in zip(masks, labels):
            rle = mu.encode(np.asfortranarray(m.numpy().astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            k += 1
            anns.append({"id": k, "image_id": info["id"], "category_id": ds.categories[int(l)]["id"], "iscrowd": 0,
                         "segmentation": rle, "area": float(mu.area(rle)), "bbox": list(mu.toBbox(rle))})
    return {"images": images, "annotations": anns, "categories": ds.categories}


def save(path: Path, net, cfg: TrainConfig, ds: CocoInstances, epoch: int, ap_v) -> None:
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save({"model": sd, "arch": cfg.arch, "num_classes": ds.num_classes, "categories": ds.categories,
                "protocol": Path(cfg.data).name, "seed": cfg.seed, "epoch": epoch, "valid_mask_ap": ap_v}, path)
