# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Fit the CPC linear probe of one benchmark on DINOv2-B features of ground-truth crops of the training split; it does
not depend on the detector. With --rule, also apply the activation rule on the validation split (needs a detector,
refiner, and the probe): soft fusion iff the probe's top-1 accuracy exceeds the detector head's.

coref-detr-fit-probe --data data/uiis10k --out weights/CPC/cpc_uiis10k_probe.npz
coref-detr-fit-probe --data data/uiis10k --rule --probe weights/CPC/cpc_uiis10k_probe.npz \
    --detector weights/CoRef-DETR/coref-detr_uiis10k_detector.pth --refiner weights/CoRef-DETR/coref-detr_uiis10k_pbr.pth
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coref_detr.data import load_coco
from coref_detr.models.dinov2 import dinov2_base
from coref_detr.post_training import cpc as CPC


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", help="probe file (.npz) to write")
    ap.add_argument("--rule", action="store_true")
    ap.add_argument("--probe")
    ap.add_argument("--detector")
    ap.add_argument("--refiner")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    encoder = dinov2_base(cache_dir=a.weights_dir, device=a.device)
    if not a.rule:
        X, y, img, C = CPC.gt_crop_features(Path(a.data) / "train", encoder, a.device)
        print(f"{len(X)} training crops, {C} categories", flush=True)
        pr = CPC.fit_probe(X, y, img, C, device=a.device)
        np.savez_compressed(a.out, **pr)
        print(f"probe (lambda {pr['lam']:g}) -> {a.out}")
        return 0
    from coref_detr.inference import Predictor
    split = Path(a.data) / "valid"
    coco = load_coco(split / "_annotations.coco.json")
    pred = Predictor(a.detector, a.refiner, device=a.device)
    recs = []
    for im in coco["images"]:
        recs += [{**r, "score": r["raw_score"]} for r in pred(split / im["file_name"], im["id"])]
    res = CPC.activation_rule(coco, recs, encoder, CPC.load_probe(a.probe), split, a.device)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
