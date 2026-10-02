# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Fit the boundary refiner (PBR) of one benchmark on the soup's own predictions for 3,000 training images.

coref-detr-fit-pbr --detector weights/CoRef-DETR/coref-detr_uiis10k_detector.pth --data data/uiis10k \
    --out weights/CoRef-DETR/coref-detr_uiis10k_pbr.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from coref_detr.data import load_coco
from coref_detr.inference import load_detector
from coref_detr.models import ARCHS
from coref_detr.post_training import pbr as PBR


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--data", required=True, help="dataset root with train/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model, ck = load_detector(a.detector, a.device, proposal_selection=False)
    split = Path(a.data) / "train"
    patches = PBR.harvest(PBR.RawDetector(model, ARCHS[ck["arch"]]["frame"]), load_coco(split / "_annotations.coco.json"), split,
                          device=a.device)
    print(f"harvested {len(patches['log'])} patches", flush=True)
    net = PBR.fit(patches, device=a.device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "patches": int(len(patches["log"])), "epochs": PBR.FIT_EPOCHS}, a.out)
    print(f"refiner -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
