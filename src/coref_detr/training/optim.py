# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Optimiser parameter groups and learning-rate schedule: AdamW (learning rate 1e-4, weight decay
1e-4; the ViT encoder 1.5e-4 with layer decay 0.8 and component decay 0.7^2, the decoder 0.7 x); a two-epoch linear
warm-up, then cosine decay to 5 % of the peak; gradient-norm clipping at 0.1."""
from __future__ import annotations

import math

import torch

LR, LR_ENCODER, WEIGHT_DECAY = 1e-4, 1.5e-4, 1e-4
LAYER_DECAY, COMPONENT_DECAY = 0.8, 0.7
WARMUP_EPOCHS, LR_MIN_FACTOR, CLIP = 2.0, 0.05, 0.1
NO_DECAY = ("bias", "norm", "embeddings", "gamma", "pos_embed", "rel_pos")


def param_groups(model: torch.nn.Module) -> list[dict]:
    """The ViT encoder: lr_encoder * 0.8^(14 - layer_id) * 0.7^2 (layer_id 0 for the embeddings, i + 1 for block i,
    14 for the rest), no weight decay for biases, norms, and embeddings; the decoder: lr * 0.7; everything else: lr."""
    groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone.0.encoder."):
            if ".embeddings." in name:
                layer_id = 0
            elif ".encoder.layer." in name:
                layer_id = int(name.split(".encoder.layer.")[1].split(".")[0]) + 1
            else:
                layer_id = 14
            lr = LR_ENCODER * LAYER_DECAY ** (14 - layer_id) * COMPONENT_DECAY ** 2
            wd = 0.0 if any(k in name for k in NO_DECAY) else WEIGHT_DECAY
        elif name.startswith("transformer.decoder."):
            lr, wd = LR * COMPONENT_DECAY, WEIGHT_DECAY
        else:
            lr, wd = LR, WEIGHT_DECAY
        groups.append({"params": [p], "lr": lr, "weight_decay": wd, "name": name})
    return groups


def lr_factor(step: int, total: int) -> float:
    warm = int(WARMUP_EPOCHS * total // 20) if total else 0
    if step < warm:
        return step / max(1, warm)
    return LR_MIN_FACTOR + (1 - LR_MIN_FACTOR) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
