# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training: one seed of a detector as in the paper (parameter groups and schedule, weight EMA, the loop with
validation and checkpoints)."""
from .ema import EMA
from .optim import lr_factor, param_groups
from .trainer import TrainConfig, train, validate

__all__ = ["TrainConfig", "train", "validate", "EMA", "param_groups", "lr_factor"]
