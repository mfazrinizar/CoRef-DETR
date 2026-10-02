# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Quality score (Q): the expected overlap over the expected union of the emitted mask under the refined posterior.
The full system scores each detection by its raw query-category score times Q."""
from __future__ import annotations

import torch


def quality(Z: torch.Tensor) -> torch.Tensor:
    """Q = sum_M p / (|M| + sum_{not M} p) on logits Z [k, H, W], with p = sigmoid(Z), M = 1[Z > 0]."""
    pi, M = Z.sigmoid(), Z > 0
    n = M.flatten(1).sum(1).float()
    inside = (pi * M).flatten(1).sum(1)
    outside = (pi * ~M).flatten(1).sum(1)
    return inside / (n + outside).clamp(min=1e-6)
