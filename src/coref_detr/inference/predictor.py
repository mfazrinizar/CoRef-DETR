# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Image -> instances: the detector with proposal selection (P) and layer averaging (L), the K = 50 highest
query-category scores, native-resolution mask logits, boundary refinement (PBR) for detections with score >= 0.02,
quality rescoring (Q), and, optionally, crop-probe category refinement (CPC)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from ..models import ARCHS, build_detector
from ..post_training import cpc as CPC
from ..post_training import pbr as PBR
from ..post_training import quality as Q
from ..post_training.layer_average import average_last_layers
from ..post_training.proposals import TAU

NUM_SELECT, SCORE_THRESHOLD = 50, 0.001
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MEM_BUDGET = 1 << 30                       # bytes of float32 native-resolution logits per upsampling chunk
BIG_PIXELS = 3_000_000                     # above this, one mask at a time (as the paper's decode)
REGIMES = {"uiis": "gate", "uiis10k": "gate", "usis10k_multi": "gate", "usis16k": "soft", "usis10k": None}


def load_detector(path, device="cpu", proposal_selection: bool = True):
    """A detector checkpoint of this repository: {"model", "arch", "num_classes", "categories", ...}."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_detector(ckpt["arch"], ckpt["num_classes"],
                           proposal_iou_threshold=TAU if proposal_selection else None)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), ckpt


class Predictor:
    """system: "full" (W + P + L + PBR + Q; pass refiner) or "native" (the detector alone: no P, L, PBR, or Q).
    probe / regime add CPC ("gate" or "soft"; None = the paper's choice for ``protocol``)."""

    def __init__(self, detector, refiner=None, probe=None, regime: str | None = None, protocol: str | None = None,
                 dinov2=None, device="cpu", system: str = "full", weights_dir="weights"):
        self.device = torch.device(device)
        native = system == "native"
        self.model, ck = load_detector(detector, self.device, proposal_selection=not native)
        self.arch = ck["arch"]
        self.frame = ARCHS[self.arch]["frame"]
        self.num_classes = int(ck["num_classes"])
        self.category_ids = [int(c["id"]) for c in ck["categories"]]
        self.layer_averaging = not native
        self.refiner = PBR.load_refiner(refiner, self.device) if (refiner and not native) else None
        self.probe = CPC.load_probe(probe) if probe else None
        self.regime = regime or REGIMES.get(protocol or ck.get("protocol"), "gate")
        self.encoder = None
        if self.probe is not None:
            from ..models.dinov2 import dinov2_base
            self.encoder = dinov2_base(dinov2, cache_dir=weights_dir, device=self.device)

    # ------------------------------------------------------------------------------------------- one image
    @torch.no_grad()
    def __call__(self, image, image_id: int = 0) -> list[dict]:
        from PIL import Image
        pil = image if isinstance(image, Image.Image) else Image.open(image)
        pil = pil.convert("RGB") if pil.mode != "RGB" else pil
        W, H = pil.size
        x = TF.to_tensor(pil).to(self.device)
        x = TF.normalize(TF.resize(x, [self.frame, self.frame]), IMAGENET_MEAN, IMAGENET_STD)[None]
        out = self.model(x)
        logits = average_last_layers(out) if self.layer_averaging else out["pred_logits"]
        C1 = logits.shape[2]
        vals, idx = torch.topk(logits.sigmoid().view(-1), NUM_SELECT)
        keep = vals > SCORE_THRESHOLD
        vals, idx = vals[keep], idx[keep]
        q_idx, labels = idx // C1, idx % C1
        boxes = out["pred_boxes"][0][q_idx].float()
        cx, cy, bw, bh = boxes.unbind(-1)
        scale = torch.tensor([W, H, W, H], device=boxes.device, dtype=boxes.dtype)
        xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1) * scale
        lowres = out["pred_masks"][0][q_idx].float()
        n = int(lowres.shape[0])
        masks = torch.empty((n, H, W), dtype=torch.bool, device=self.device)
        quality = torch.ones(n, device=self.device)
        img_t = PBR.image_tensor(np.asarray(pil), self.device) if self.refiner is not None else None
        per = 1 if H * W > BIG_PIXELS else max(1, min(n, MEM_BUDGET // max(1, H * W * 4)))
        for s in range(0, n, per):
            Z = F.interpolate(lowres[s:s + per, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            if self.refiner is not None:
                sel = torch.nonzero(vals[s:s + per] >= PBR.SCORE_MIN)[:, 0]
                if sel.numel():
                    Z[sel] = PBR.refine(Z[sel], img_t, self.refiner)
                quality[s:s + per] = Q.quality(Z)
            masks[s:s + per] = Z > 0
            del Z
        recs = []
        from pycocotools import mask as mu
        for j in range(n):
            lab = int(labels[j])
            if lab >= self.num_classes:                       # the "no object" slot can take a top-50 place
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy[j])
            rle = mu.encode(np.asfortranarray(masks[j].cpu().numpy().astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            raw, q = float(vals[j]), float(quality[j])
            recs.append({"image_id": image_id, "category": lab, "category_id": self.category_ids[lab],
                         "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], "segmentation": rle,
                         "raw_score": raw, "q": q, "score": raw * max(q, 0.0) if self.refiner is not None else raw})
        if self.probe is not None and self.regime and recs:
            work = [{**r, "score": r["raw_score"]} for r in recs]
            revised, _ = CPC.refine_categories(work, pil, self.encoder, self.probe, self.regime, self.device)
            recs = [{**r, "category_id": self.category_ids[int(r["category"])]} for r in revised]
        return recs


def to_coco(recs: list[dict]) -> list[dict]:
    """COCO results, with the detector's box (the evaluator scores the masks and ignores the box)."""
    return [{"image_id": r["image_id"], "category_id": r["category_id"], "bbox": r["bbox"],
             "segmentation": r["segmentation"], "score": r["score"]} for r in recs]


def predict_split(predictor: Predictor, coco: dict, image_dir, log_every: int = 100) -> list[dict]:
    out = []
    for k, im in enumerate(coco["images"], 1):
        out += to_coco(predictor(Path(image_dir) / im["file_name"], int(im["id"])))
        if log_every and k % log_every == 0:
            print(f"  {k}/{len(coco['images'])} images", flush=True)
    return out
