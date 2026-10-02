# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Data: COCO-format instance segmentation splits (loading, the size cap, resizing, batching) and the training-batch
augmentation."""
from .augment import AUGMENTATION, IMAGENET_MEAN, IMAGENET_STD, BatchAugmentation
from .coco_instances import CocoInstances, collate, load_coco

__all__ = ["CocoInstances", "collate", "load_coco", "BatchAugmentation", "AUGMENTATION", "IMAGENET_MEAN",
           "IMAGENET_STD"]
