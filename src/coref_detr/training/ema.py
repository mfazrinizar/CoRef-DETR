# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Exponential moving average of the weights (decay 0.993, warm-up tau 100)."""
from __future__ import annotations

import copy
import math

import torch

EMA_DECAY, EMA_TAU = 0.993, 100.0


class EMA:
    """Exponential moving average of parameters and buffers; the first update copies the weights."""

    def __init__(self, model: torch.nn.Module):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        src = model.state_dict()
        if self.n == 0:
            self.module.load_state_dict(src)
        else:
            d = EMA_DECAY * (1 - math.exp(-(self.n + 1) / EMA_TAU))
            for k, v in self.module.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(src[k].detach(), alpha=1 - d)
                else:
                    v.copy_(src[k])
        self.n += 1
