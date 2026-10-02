# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""COCO mask AP as reported in the paper: pycocotools at the original image resolution, COCO size strata, except on
USIS16K, whose benchmark defines the strata by the fraction of the image area (< 5 %, 5-30 %, > 30 %)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
USIS_AREA_RANGES = [[0.0, 1e10], [0.0, 0.05], [0.05, 0.30], [0.30, 1e10]]


def _normalise_areas(coco) -> None:
    """Areas as fractions of the image area (zero areas fall back to the box area, as the paper's evaluator does)."""
    for a in coco.anns.values():
        area = float(a.get("area") or _box_area(a.get("bbox")))
        im = coco.imgs.get(int(a.get("image_id", -1)), {})
        pixels = float(im.get("width", 0) or 0) * float(im.get("height", 0) or 0)
        a["area"] = area / pixels if pixels > 0 else 0.0


def _box_area(b) -> float:
    if not b or len(b) < 4:
        return 0.0
    return max(0.0, float(b[2])) * max(0.0, float(b[3]))


def evaluate(annotations, predictions, area_protocol: str = "coco", verbose: bool = False) -> dict:
    """annotations: path to a COCO ground-truth file; predictions: path or list of COCO results (segmentation as
    RLE; keep each record's bbox, which the USIS16K area fallback reads). area_protocol: "coco" or "usis".
    Returns the twelve COCO statistics in percent."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    def quiet():
        return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with quiet():
        gt = COCO(str(annotations))
        if isinstance(predictions, (str, Path)):
            predictions = json.loads(Path(predictions).read_text())
        if not predictions:
            return {k: 0.0 for k in STAT_NAMES}
        dt = gt.loadRes(predictions)
        if area_protocol == "usis":
            _normalise_areas(gt)
            _normalise_areas(dt)
        E = COCOeval(gt, dt, iouType="segm")
        if area_protocol == "usis":
            E.params.areaRng = [list(r) for r in USIS_AREA_RANGES]
            E.params.areaRngLbl = ["all", "small", "medium", "large"]
    with quiet():
        E.evaluate()
        E.accumulate()
        E.summarize()
    return {k: 100.0 * float(v) for k, v in zip(STAT_NAMES, E.stats)}
