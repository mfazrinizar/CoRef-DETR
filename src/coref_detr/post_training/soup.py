# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Weight soup (W): the seeds' checkpoints averaged in double precision (model soups, Wortsman et al., 2022)."""
from __future__ import annotations

import torch


def state_dict_of(ckpt) -> dict:
    """The model state dict of a checkpoint written by coref-detr-train, by RF-DETR, or by this package's export."""
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]
    if isinstance(ckpt, dict) and "ema" in ckpt and isinstance(ckpt["ema"], dict):
        return ckpt["ema"]
    return ckpt


def soup(state_dicts: list[dict]) -> dict:
    """theta_W = (1 / n) sum_k theta_k, accumulated in float64 and cast back to each tensor's dtype; non-float buffers
    must agree across the ingredients."""
    keys = list(state_dicts[0])
    for sd in state_dicts[1:]:
        if list(sd) != keys:
            raise ValueError("the checkpoints have different parameters")
    w = 1.0 / len(state_dicts)
    out = {}
    for k in keys:
        t0 = state_dicts[0][k]
        if t0.is_floating_point():
            acc = None
            for sd in state_dicts:
                acc = sd[k].double() * w if acc is None else acc + sd[k].double() * w
            out[k] = acc.to(t0.dtype)
        else:
            if any(not torch.equal(sd[k], t0) for sd in state_dicts[1:]):
                raise ValueError(f"non-float buffer {k} differs between the checkpoints")
            out[k] = t0.clone()
    return out
