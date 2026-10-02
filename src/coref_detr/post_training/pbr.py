# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Posterior-conditioned boundary refinement (PBR), and fitting the refiner.

PBR corrects a mask-logit field in 32 x 32 patches centred on the 16-pixel cells that hold a boundary pixel of the mask
(a pixel removed by a 3 x 3 erosion, the image border counting as foreground). At most 64 cells per mask are kept,
subsampled evenly; overlapping corrections are averaged; pixels outside every patch keep their logits. The quality
score Q computed on the refined logits is in ``quality.py``.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCORE_MIN = 0.02          # detections below this raw score are not refined
CELL, PATCH, MAX_PATCHES = 16, 32, 64
NET_BATCH = 1024
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# fitting recipe: 3,000 training images, 12 boundary patches per matched instance, 12 epochs of AdamW, batch 512
FIT_IMAGES, FIT_PER_INSTANCE, FIT_EPOCHS, FIT_BATCH, FIT_SEED = 3000, 12, 12, 512, 17


class BoundaryRefiner(nn.Module):
    """r_phi: six 3 x 3 convolution-GELU layers of width 32 (dilations 1, 1, 2, 4, 2, 1) and a zero-initialised 1 x 1
    output layer, so the network starts as the identity. Input: the normalised RGB patch, the clipped logit z / 8, and
    the uncertainty band 1[0.1 < sigmoid(z) < 0.9]. Output: the corrected logit z + Delta. 47,745 parameters."""

    def __init__(self, width: int = 32):
        super().__init__()
        layers, cin = [], 5
        for d in (1, 1, 2, 4, 2, 1):
            layers += [nn.Conv2d(cin, width, 3, padding=d, dilation=d), nn.GELU()]
            cin = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rgb: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
        pi = logit.sigmoid()
        band = ((pi > 0.1) & (pi < 0.9)).float()
        x = torch.cat([rgb, (logit / 8).clamp(-2, 2), band], 1)
        return logit + self.head(self.body(x))


def load_refiner(path, device="cpu") -> BoundaryRefiner:
    net = BoundaryRefiner()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["state"] if "state" in ckpt else ckpt)
    return net.to(device).eval()


def image_tensor(img: np.ndarray, device) -> torch.Tensor:
    """uint8 [H, W, 3] -> ImageNet-normalised float [3, H, W]."""
    mean = torch.tensor(MEAN, device=device)[:, None, None]
    std = torch.tensor(STD, device=device)[:, None, None]
    return (torch.from_numpy(np.ascontiguousarray(img)).to(device).permute(2, 0, 1).float() / 255 - mean) / std


@torch.no_grad()
def refine(Z: torch.Tensor, img_t: torch.Tensor, net: BoundaryRefiner) -> torch.Tensor:
    """Z: [k, H, W] native-resolution mask logits; img_t: [3, H, W] normalised image. Returns the corrected logits."""
    k, H, W = Z.shape
    if H < PATCH or W < PATCH or k == 0:
        return Z
    m = (Z > 0).float()[:, None]
    er = -F.max_pool2d(-m, 3, 1, 1)                                      # 3 x 3 erosion, border = foreground
    bd = (m > 0) & ~(er > 0)
    cellmap = F.max_pool2d(bd.float(), CELL, CELL, ceil_mode=True)[:, 0] > 0
    del m, er, bd
    nz = cellmap.nonzero()                                               # (mask, cell row, cell col), row-major
    if nz.shape[0] == 0:
        return Z
    counts = torch.bincount(nz[:, 0], minlength=k).cpu().numpy()
    keep, off = [], 0
    for c in counts:
        if c > MAX_PATCHES:
            keep.append(off + np.linspace(0, c - 1, MAX_PATCHES).astype(int))
        elif c:
            keep.append(off + np.arange(c))
        off += int(c)
    nz = nz[torch.from_numpy(np.concatenate(keep)).to(Z.device)]
    mi = nz[:, 0]
    y0 = (nz[:, 1] * CELL + CELL // 2 - PATCH // 2).clamp(0, H - PATCH)
    x0 = (nz[:, 2] * CELL + CELL // 2 - PATCH // 2).clamp(0, W - PATCH)
    ar = torch.arange(PATCH, device=Z.device)
    rows, cols = (y0[:, None] + ar)[:, :, None], (x0[:, None] + ar)[:, None, :]
    rgb = img_t[:, rows, cols].permute(1, 0, 2, 3).contiguous()          # [N, 3, 32, 32]
    flat = (mi[:, None, None] * (H * W) + rows * W + cols).reshape(-1)
    cnt = torch.zeros(k * H * W, device=Z.device)
    cnt.index_add_(0, flat, torch.ones(flat.shape[0], device=Z.device))
    cov = cnt > 0
    lg = Z[mi[:, None, None], rows, cols][:, None]                      # [N, 1, 32, 32]
    out = torch.cat([net(rgb[s:s + NET_BATCH], lg[s:s + NET_BATCH])[:, 0].float()
                     for s in range(0, rgb.shape[0], NET_BATCH)])
    acc = torch.zeros(k * H * W, device=Z.device)
    acc.index_add_(0, flat, out.reshape(-1))
    new = Z.reshape(-1).clone()
    new[cov] = acc[cov] / cnt[cov]
    return new.view(k, H, W)


# --------------------------------------------------------------------------------------------------------- fitting
class RawDetector:
    """The detector alone (no proposal selection or layer averaging), on the image as RF-DETR prepares it: the input
    whose logits ``harvest`` reads."""

    def __init__(self, model, frame):
        self.model, self.frame = model, frame

    def forward_raw(self, pil, device):
        import torchvision.transforms.functional as TF
        x = TF.to_tensor(pil).to(device)
        x = TF.normalize(TF.resize(x, [self.frame, self.frame]), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return self.model(x[None])


def harvest(detector, coco: dict, image_dir, device="cpu", n_images: int = FIT_IMAGES, log_every: int = 200) -> dict:
    """Training patches of one benchmark: for 3,000 random training images (seed 17) that hold a non-crowd instance,
    each instance is matched to the query with the highest box IoU (>= 0.5), and 12 boundary pixels of that query's mask
    give 32 x 32 patches of RGB, the native-resolution logit, and the ground-truth mask. `detector` is a
    ``RawDetector`` (soup weights, no proposal selection or layer averaging)."""
    from PIL import Image
    from pycocotools import mask as mu
    from pathlib import Path
    by_img = {}
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0):
            by_img.setdefault(int(a["image_id"]), []).append(a)
    ims = [im for im in coco["images"] if int(im["id"]) in by_img]
    rng = random.Random(FIT_SEED)
    if n_images and len(ims) > n_images:
        ims = rng.sample(ims, n_images)
    RGB, LOG, GT = [], [], []
    h2 = PATCH // 2
    for n_im, im in enumerate(ims, 1):
        pil = Image.open(Path(image_dir) / im["file_name"]).convert("RGB")
        H, W = im["height"], im["width"]
        with torch.no_grad():
            o = detector.forward_raw(pil, device=device)
        boxes = o["pred_boxes"][0].float()
        img = np.asarray(pil)
        for g_ann in by_img[int(im["id"])]:
            bx, by, bw, bh = g_ann["bbox"]
            g = torch.tensor([(bx + bw / 2) / W, (by + bh / 2) / H, bw / W, bh / H], device=boxes.device)
            A, B = _xyxy(boxes), _xyxy(g[None])
            lt, rb = torch.max(A[:, :2], B[:, :2]), torch.min(A[:, 2:], B[:, 2:])
            inter = (rb - lt).clamp(min=0).prod(-1)
            iou = inter / ((A[:, 2:] - A[:, :2]).prod(-1) + (B[:, 2:] - B[:, :2]).prod(-1) - inter + 1e-9)
            j = int(iou.argmax())
            if iou[j] < 0.5:
                continue
            grid = o["pred_masks"][0, j].float().cpu()
            z = F.interpolate(grid[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
            seg = g_ann["segmentation"]
            rle = mu.merge(mu.frPyObjects(seg, H, W)) if isinstance(seg, list) else seg
            gt = mu.decode(rle).astype(bool)
            m = (z > 0).astype(np.uint8)
            bd = m ^ erode3(m)
            ys, xs = np.nonzero(bd)
            if len(ys) == 0:
                continue
            for kk in rng.sample(range(len(ys)), min(FIT_PER_INSTANCE, len(ys))):
                if H < PATCH or W < PATCH:
                    continue
                cy, cx = int(ys[kk]), int(xs[kk])
                y0, x0 = min(max(cy - h2, 0), max(H - PATCH, 0)), min(max(cx - h2, 0), max(W - PATCH, 0))
                RGB.append(img[y0:y0 + PATCH, x0:x0 + PATCH].copy())
                LOG.append(z[y0:y0 + PATCH, x0:x0 + PATCH].astype(np.float16))
                GT.append(gt[y0:y0 + PATCH, x0:x0 + PATCH].copy())
        if log_every and n_im % log_every == 0:
            print(f"  harvest: {n_im}/{len(ims)} images, {len(RGB)} patches", flush=True)
    return {"rgb": np.stack(RGB), "log": np.stack(LOG), "gt": np.stack(GT)}


def fit(patches: dict, device="cpu", log=print) -> BoundaryRefiner:
    """Binary cross-entropy on the corrected logits, AdamW (lr 1e-3, weight decay 1e-4), batch 512, 12 epochs."""
    rgb_all = torch.from_numpy(patches["rgb"])
    log_all = torch.from_numpy(patches["log"])
    gt_all = torch.from_numpy(patches["gt"])
    n = len(log_all)
    torch.manual_seed(FIT_SEED)
    net = BoundaryRefiner().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    mean = torch.tensor(MEAN)[None, :, None, None]
    std = torch.tensor(STD)[None, :, None, None]
    for ep in range(FIT_EPOCHS):
        perm = np.random.RandomState(ep).permutation(n)
        tot = 0.0
        for s in range(0, n, FIT_BATCH):
            idx = torch.from_numpy(perm[s:s + FIT_BATCH])
            rgb = ((rgb_all[idx].permute(0, 3, 1, 2).float() / 255 - mean) / std).to(device)
            lg = log_all[idx][:, None].float().to(device)
            gt = gt_all[idx][:, None].float().to(device)
            loss = bce(net(rgb, lg), gt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        log(f"  refiner epoch {ep + 1}/{FIT_EPOCHS}: BCE {tot / n:.4f}")
    return net.eval()


def erode3(m: np.ndarray) -> np.ndarray:
    """3 x 3 binary erosion with the image border counted as foreground (OpenCV's cv2.erode default)."""
    H, W = m.shape
    p = np.pad(m, 1, constant_values=1)
    er = np.ones_like(m)
    for dy in range(3):
        for dx in range(3):
            er &= p[dy:dy + H, dx:dx + W]
    return er


def _xyxy(t: torch.Tensor) -> torch.Tensor:
    return torch.stack([t[..., 0] - t[..., 2] / 2, t[..., 1] - t[..., 3] / 2,
                        t[..., 0] + t[..., 2] / 2, t[..., 1] + t[..., 3] / 2], -1)
