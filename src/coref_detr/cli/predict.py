# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Run a system on a COCO split (writes COCO results, optionally scores them) or on single images.

CoRef-DETR + CPC on the USIS16K test split, scored:
  coref-detr-predict --system coref --cpc --protocol usis16k --split data/usis16k/test --eval
Explicit files:
  coref-detr-predict --detector weights/CoRef-DETR/coref-detr_usis16k_detector.pth \
      --refiner weights/CoRef-DETR/coref-detr_usis16k_pbr.pth --probe weights/CPC/cpc_usis16k_probe.npz \
      --split data/usis16k/test --out preds.json
Images:
  coref-detr-predict --system coref --protocol uiis10k --images a.jpg b.jpg --out preds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from coref_detr.data import load_coco
from coref_detr.evaluation import evaluate
from coref_detr.inference import Predictor, predict_split, to_coco

FILES = {  # system -> (detector, refiner) paths in --weights-dir, the layout of the released weights folder
    "coref": ("CoRef-DETR/coref-detr_{p}_detector.pth", "CoRef-DETR/coref-detr_{p}_pbr.pth"),
    "coref_hr": ("CoRef-DETR-HR/coref-detr-hr_{p}_detector.pth", "CoRef-DETR-HR/coref-detr-hr_{p}_pbr.pth"),
    "baseline": ("Baseline/baseline_{p}_s{seed}.pth", None),
}
PROBE = "CPC/cpc_{p}_probe.npz"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=sorted(FILES), help="pick the released files of a protocol by name")
    ap.add_argument("--protocol", help="uiis, uiis10k, usis10k, usis10k_multi, or usis16k")
    ap.add_argument("--seed", type=int, default=17, help="baseline seed (17, 29, 43)")
    ap.add_argument("--cpc", action="store_true", help="add the crop-probe category branch")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--detector")
    ap.add_argument("--refiner")
    ap.add_argument("--probe")
    ap.add_argument("--regime", choices=("gate", "soft"))
    ap.add_argument("--split", help="a COCO split directory (images + _annotations.coco.json)")
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--out", default="predictions.json")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    wd = Path(a.weights_dir)
    det, ref, probe = a.detector, a.refiner, a.probe
    if a.system:
        d, r = FILES[a.system]
        det = det or str(wd / d.format(p=a.protocol, seed=a.seed))
        ref = ref or (str(wd / r.format(p=a.protocol)) if r else None)
        if a.cpc and not probe:
            probe = str(wd / PROBE.format(p=a.protocol))
    system = "native" if a.system == "baseline" else "full"
    pred = Predictor(det, ref, probe, a.regime, a.protocol, device=a.device, system=system, weights_dir=wd)
    if a.split:
        split = Path(a.split)
        coco = load_coco(split / "_annotations.coco.json")
        res = predict_split(pred, coco, split)
    else:
        res = []
        for k, path in enumerate(a.images or []):
            res += to_coco(pred(path, k))
    Path(a.out).write_text(json.dumps(res))
    print(f"{len(res)} detections -> {a.out}")
    if a.eval and a.split:
        area = "usis" if (a.protocol == "usis16k" or "usis16k" in str(a.split)) else "coco"
        print(json.dumps({k: round(v, 2) for k, v in evaluate(Path(a.split) / "_annotations.coco.json", res, area).items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
