# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Inference: the end-to-end predictor (the detector with the post-training components) and COCO result export."""
from .predictor import REGIMES, Predictor, load_detector, predict_split, to_coco

__all__ = ["Predictor", "load_detector", "predict_split", "to_coco", "REGIMES"]
