# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CoRef-DETR: decoupled global context and selective boundary-category refinement for underwater instance
segmentation.

    models          the detectors (baseline, coref = DGC, coref_hr), adapted from RF-DETR
    post_training   the post-training components: W, P, L, PBR, Q and CPC
    data            COCO-format datasets and training augmentation
    training        the training loop of one seed
    inference       the end-to-end predictor
    evaluation      COCO mask AP with the paper's conventions
    cli             the coref-detr-* commands
"""
from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["Predictor", "build_detector", "evaluate", "__version__"]


def __getattr__(name: str):
    if name == "Predictor":
        from .inference import Predictor
        return Predictor
    if name == "build_detector":
        from .models import build_detector
        return build_detector
    if name == "evaluate":
        from .evaluation import evaluate
        return evaluate
    raise AttributeError(f"module 'coref_detr' has no attribute {name!r}")
