# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""COCO mask AP as reported in the paper: pycocotools at the original image resolution, size strata by mask area (COCO
cuts), except on USIS16K, whose benchmark defines the strata by fraction of the image area (< 5 %, 5-30 %, > 30 %)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
USIS_AREA_RANGES = [[0.0, 1e10], [0.0, 0.05], [0.05, 0.30], [0.30, 1e10]]


def _normalise_areas(coco) -> None:
    """Areas as fractions of the image area."""
    for a in coco.anns.values():
        im = coco.imgs[a["image_id"]]
        pixels = float(im["width"]) * float(im["height"])
        a["area"] = float(a["area"]) / pixels if pixels > 0 else 0.0


def evaluate(annotations, predictions, area_protocol: str = "coco", verbose: bool = False) -> dict:
    """annotations: path to a COCO ground-truth file; predictions: path or list of COCO results (segmentation as
    compressed RLE; a bbox is ignored, so every detection's area is its mask area). area_protocol: "coco" or "usis".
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
        # without a bbox, loadRes sets each detection's area to its mask area (with one, to its box area)
        dt = gt.loadRes([{k: r[k] for k in ("image_id", "category_id", "score", "segmentation")} for r in predictions])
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
