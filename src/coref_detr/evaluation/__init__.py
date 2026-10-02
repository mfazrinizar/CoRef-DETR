# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Evaluation: COCO mask AP with the paper's conventions (pycocotools at the original image resolution; COCO size
strata, or USIS16K's strata by fraction of the image area)."""
from .mask_ap import STAT_NAMES, USIS_AREA_RANGES, evaluate

__all__ = ["evaluate", "STAT_NAMES", "USIS_AREA_RANGES"]
