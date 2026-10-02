# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Crop-probe category refinement (CPC).

In each image the distinct masks of the kept detections are ranked by their highest raw category score and the top
three are encoded: a square crop of 1.2 x the longer side of the mask's box (zero padding outside the image), resized
to 224 x 224 (bicubic) and fed to a frozen DINOv2-B; the feature concatenates the class token and the mean patch token.
A linear softmax probe maps the standardised feature to category posteriors. The category scores of the selected
masks are then revised by soft fusion or by the disagreement gate (the regime a validation rule fixes per benchmark);
every other detection keeps its Full score s * q. No mask is changed. The probe is fitted on the features of the
ground-truth crops of the training split (``gt_crop_features``, ``fit_probe``), and ``activation_rule`` picks the regime.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data import load_coco

TOPN, CROP, CONTEXT = 3, 224, 1.2
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ALPHA, FLOOR = 0.5, 1e-4                    # soft fusion
TAU_G, LAMBDA_G = 0.8, 0.5                  # disagreement gate
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2)          # probe penalty grid (5-fold, image-grouped cross-validation)


# ------------------------------------------------------------------------------------------------------- features
def crop_box(box) -> tuple[int, int, int, int]:
    """The square crop around an [x, y, w, h] box."""
    x, y, w, h = box
    side = max(w, h, 1.0) * CONTEXT
    cx, cy = x + w / 2, y + h / 2
    return tuple(int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))


def crops(pil, boxes) -> np.ndarray:
    """uint8 [n, 224, 224, 3]; PIL fills the area outside the image with zeros."""
    from PIL import Image
    out = np.empty((len(boxes), CROP, CROP, 3), np.uint8)
    for j, b in enumerate(boxes):
        out[j] = np.asarray(pil.crop(crop_box(b)).resize((CROP, CROP), Image.BICUBIC))
    return out


@torch.no_grad()
def features(encoder, crops_u8: np.ndarray, device, half: bool | None = None) -> np.ndarray:
    """[CLS, mean patch token] of DINOv2's last hidden state, one view per crop, as float16 (1536-d for DINOv2-B).
    ``half=None`` runs the encoder in FP16 on CUDA and in FP32 elsewhere."""
    if len(crops_u8) == 0:
        return np.zeros((0, 2 * encoder.layernorm.normalized_shape[0]), np.float16)
    half = (torch.device(device).type == "cuda") if half is None else half
    dt = torch.float16 if half else torch.float32
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    x = torch.from_numpy(crops_u8).to(device).permute(0, 3, 1, 2).float().div_(255)
    x = ((x - mean) / std).to(dt)
    h = encoder.to(dt)(x)
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------------------------------------------------- probe
def standardise(X: np.ndarray, mu=None, sd=None):
    X = X.astype(np.float32)
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-6
    return (X - mu) / sd, mu, sd


def posterior(probe: dict, X: np.ndarray) -> np.ndarray:
    Xs, _, _ = standardise(X, probe["mu"], probe["sd"])
    lo = Xs @ probe["W"] + probe["b"]
    lo -= lo.max(1, keepdims=True)
    p = np.exp(lo)
    return p / p.sum(1, keepdims=True)


def _fit(X: np.ndarray, y: np.ndarray, C: int, lam: float, device):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    W = torch.zeros(Xt.shape[1], C, device=device, requires_grad=True)
    b = torch.zeros(C, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xt @ W + b, yt) + lam * (W * W).sum()
        loss.backward()
        return loss
    for _ in range(2):
        opt.step(closure)
    return W.detach(), b.detach()


def fit_probe(X: np.ndarray, y: np.ndarray, image_id: np.ndarray, C: int, device="cpu", log=print) -> dict:
    """l2-penalised multinomial logistic regression on standardised features; the penalty minimises the held-out
    log-loss of 5-fold, image-grouped cross-validation (seed 17), then the probe is refitted on all of train."""
    X, mu, sd = standardise(X)
    uimg = np.unique(image_id)
    fold_of = dict(zip(uimg.tolist(), np.random.default_rng(17).permutation(len(uimg)) % 5))
    fold = np.asarray([fold_of[int(i)] for i in image_id])
    cv = {}
    for lam in LAMBDAS:
        ll, acc = 0.0, 0.0
        for k in range(5):
            a, b_ = fold != k, fold == k
            if not b_.any() or not a.any():
                continue
            W, bb = _fit(X[a], y[a], C, lam, device)
            with torch.no_grad():
                lo = torch.as_tensor(X[b_], device=device) @ W + bb
                ll += float(F.cross_entropy(lo, torch.as_tensor(y[b_], device=device))) * b_.sum()
                acc += float((lo.argmax(1).cpu().numpy() == y[b_]).sum())
        cv[lam] = {"logloss": ll / len(y), "top1": acc / len(y)}
        log(f"  probe CV lambda {lam:g}: log-loss {cv[lam]['logloss']:.4f}, top-1 {cv[lam]['top1']:.4f}")
    lam = min(cv, key=lambda v: cv[v]["logloss"])
    W, bb = _fit(X, y, C, lam, device)
    return {"W": W.cpu().numpy(), "b": bb.cpu().numpy(), "mu": mu, "sd": sd, "lam": lam}


def load_probe(path) -> dict:
    z = np.load(path)
    return {"W": z["W"], "b": z["b"], "mu": z["mu"], "sd": z["sd"]}


# --------------------------------------------------------------------------------------------- category update
def unique_masks(recs: list[dict]) -> tuple[list[int], list[dict], dict]:
    """Distinct masks in first-occurrence order (identity = image id and RLE string)."""
    img, rle, index = [], [], {}
    for r in recs:
        k = (int(r["image_id"]), r["segmentation"]["counts"])
        if k not in index:
            index[k] = len(img)
            img.append(k[0])
            rle.append(r["segmentation"])
    return img, rle, index


def _arrays(recs: list[dict], index: dict) -> dict:
    return {"s": np.asarray([float(r["score"]) for r in recs]),
            "e": np.asarray([max(float(r["q"]), 0.0) for r in recs]),
            "m": np.asarray([index[(int(r["image_id"]), r["segmentation"]["counts"])] for r in recs], np.int64),
            "c": np.asarray([int(r["category"]) for r in recs], np.int64)}


def soft_fusion(recs: list[dict], A: dict, P: np.ndarray) -> list[dict]:
    """s' = s^(1-a) max(p, eps)^a q; the probe's top category, if absent from a mask's hypotheses, is added with the
    mask's lowest raw score."""
    sc = A["s"] ** (1 - ALPHA) * np.maximum(P[A["m"], A["c"]], FLOOR) ** ALPHA * A["e"]
    out = [{**r, "score": float(v)} for r, v in zip(recs, sc)]
    top = P.argmax(1)
    have, smin, first = defaultdict(set), {}, {}
    for k, (m, c, s) in enumerate(zip(A["m"].tolist(), A["c"].tolist(), A["s"].tolist())):
        have[m].add(c)
        smin[m] = min(smin.get(m, s), s)
        first.setdefault(m, k)
    for m, k in first.items():
        c = int(top[m])
        if c not in have[m]:
            v = smin[m] ** (1 - ALPHA) * max(P[m, c], FLOOR) ** ALPHA * A["e"][k]
            out.append({**recs[k], "category": c, "score": float(v)})
    return out


def gate(recs: list[dict], A: dict, P: np.ndarray) -> list[dict]:
    """When the probe's top category differs from the head's and its posterior is >= 0.8, the head's hypotheses of
    the mask are scaled by 0.5, the probe's category receives the mask's top raw score, and all scores take q."""
    top_s, top_c = {}, {}
    rows, by_mc = defaultdict(list), defaultdict(dict)
    for k, (m, c, s) in enumerate(zip(A["m"].tolist(), A["c"].tolist(), A["s"].tolist())):
        if s > top_s.get(m, -1.0):
            top_s[m], top_c[m] = s, c
        rows[m].append(k)
        by_mc[m].setdefault(c, k)
    c_p, p_max = P.argmax(1), P.max(1)
    s = A["s"].copy()
    add = []
    for m in [m for m in top_c if int(c_p[m]) != top_c[m] and p_max[m] >= TAU_G]:
        cp = int(c_p[m])
        s[rows[m]] = A["s"][rows[m]] * LAMBDA_G
        if cp in by_mc[m]:
            s[by_mc[m][cp]] = top_s[m]
        else:
            add.append((rows[m][0], cp, top_s[m]))
    sc = s * A["e"]
    out = [{**r, "score": float(v)} for r, v in zip(recs, sc)]
    for k, cp, o in add:
        out.append({**recs[k], "category": cp, "score": float(o * A["e"][k])})
    return out


def refine_categories(recs: list[dict], pil, encoder, probe: dict, regime: str, device) -> tuple[list[dict], int]:
    """One image's detections ({image_id, category (0-based), segmentation (RLE), score (raw), q}) -> revised records
    with the final score in "score". regime: "soft" or "gate". Returns (records, number of crops)."""
    from pycocotools import mask as mu
    if not recs:
        return [], 0
    img, rle, index = unique_masks(recs)
    A = _arrays(recs, index)
    top = np.zeros(len(img))
    np.maximum.at(top, A["m"], A["s"])
    keep = sorted(sorted(range(len(img)), key=lambda m: -top[m])[:TOPN])
    boxes = mu.toBbox([rle[m] for m in keep]).tolist()
    X = features(encoder, crops(pil, boxes), device)
    P = np.zeros((len(img), probe["W"].shape[1]), np.float32)
    P[np.asarray(keep, np.int64)] = posterior(probe, X)
    if regime == "gate":
        return gate(recs, A, P), len(keep)                  # masks not encoded have P = 0: the gate cannot fire
    kept = np.zeros(len(img), bool)
    kept[keep] = True
    out = soft_fusion(recs, A, P)
    for k in np.nonzero(~kept[A["m"]])[0]:
        out[k]["score"] = float(A["s"][k] * A["e"][k])      # a mask not encoded keeps its Full score
    extra = [r for r in out[len(recs):] if kept[index[(int(r["image_id"]), r["segmentation"]["counts"])]]]
    return out[:len(recs)] + extra, len(keep)


# --------------------------------------------------------------------------------------------- probe training data
def gt_crop_features(split, encoder, device, batch: int = 64):
    """DINOv2 features of the ground-truth crops of a split, for fitting the probe: (X, y, image ids, number of
    categories), y being the 0-based index of the category id."""
    from PIL import Image, ImageOps
    split = Path(split)
    g = load_coco(split / "_annotations.coco.json")
    cats = sorted(c["id"] for c in g["categories"])
    index = {c: i for i, c in enumerate(cats)}
    by, lab = defaultdict(list), defaultdict(list)
    for a in sorted(g["annotations"], key=lambda a: (a["image_id"], a["id"])):
        by[a["image_id"]].append(a["bbox"])
        lab[a["image_id"]].append(index[a["category_id"]])
    info = {im["id"]: im for im in g["images"]}
    X, y, img_ids, buf = [], [], [], []
    for n, i in enumerate(sorted(by), 1):
        im = info[i]
        pil = Image.open(split / im["file_name"]).convert("RGB")
        if pil.size != (im["width"], im["height"]):
            pil = ImageOps.exif_transpose(pil)
        if pil.size != (im["width"], im["height"]):
            pil = pil.resize((im["width"], im["height"]), Image.BICUBIC)
        buf.append(crops(pil, by[i]))
        y += lab[i]
        img_ids += [i] * len(by[i])
        if sum(len(b) for b in buf) >= batch:
            X.append(features(encoder, np.concatenate(buf), device))
            buf = []
        if n % 500 == 0:
            print(f"  features: {n}/{len(by)} images", flush=True)
    if buf:
        X.append(features(encoder, np.concatenate(buf), device))
    return np.concatenate(X), np.asarray(y, np.int64), np.asarray(img_ids, np.int64), len(cats)


# ----------------------------------------------------------------------------------------------- activation rule
def activation_rule(coco: dict, recs: list[dict], encoder, probe: dict, image_dir, device) -> dict:
    """Soft fusion iff the probe's top-1 accuracy exceeds the detector head's on validation objects. Each non-crowd
    ground-truth object is matched to the distinct predicted mask with the highest raw score among those with IoU >=
    0.5; the head's class is that mask's top raw-score class. recs: raw (pre-CPC) records with 0-based "category"."""
    import contextlib
    import io
    from PIL import Image
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = coco
        gt.createIndex()
    cats = sorted(c["id"] for c in coco["categories"])
    by_img = defaultdict(dict)
    for r in recs:
        m = by_img[int(r["image_id"])].setdefault(r["segmentation"]["counts"], [r["segmentation"], {}])
        c = cats[int(r["category"])]
        m[1][c] = max(m[1].get(c, 0.0), float(r["score"]))
    gts, heads, boxes = [], [], defaultdict(list)
    for img in sorted(gt.getImgIds()):
        anns = gt.loadAnns(gt.getAnnIds(imgIds=img, iscrowd=False))
        masks = list(by_img.get(img, {}).values())
        if not anns or not masks:
            continue
        g = [gt.annToRLE(a) for a in anns]
        iou = np.asarray(mu.iou([m[0] for m in masks], g, [0] * len(g))).reshape(len(masks), len(g))
        top = np.asarray([max(m[1].values()) for m in masks])
        for j, a in enumerate(anns):
            ok = np.nonzero(iou[:, j] >= 0.5)[0]
            if not len(ok):
                continue
            k = int(ok[np.argmax(top[ok])])
            boxes[img].append((len(gts), mu.toBbox(masks[k][0]).tolist()))
            gts.append(a["category_id"])
            heads.append(max(masks[k][1], key=masks[k][1].get))
    probe_cls = np.zeros(len(gts), np.int64)
    for img, items in boxes.items():
        info = gt.imgs[img]
        pil = Image.open(Path(image_dir) / info["file_name"]).convert("RGB")
        P = posterior(probe, features(encoder, crops(pil, [b for _, b in items]), device))
        for (row, _), c in zip(items, P.argmax(1)):
            probe_cls[row] = cats[int(c)]
    gts, heads = np.asarray(gts), np.asarray(heads)
    acc_probe = float((probe_cls == gts).mean()) if len(gts) else 0.0
    acc_head = float((heads == gts).mean()) if len(gts) else 0.0
    return {"objects": int(len(gts)), "probe_top1": acc_probe, "head_top1": acc_head,
            "regime": "soft" if acc_probe > acc_head else "gate"}
