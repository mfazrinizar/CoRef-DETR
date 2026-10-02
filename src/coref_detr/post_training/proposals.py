# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Proposal selection (P).

In eval mode, the detector replaces the native top-k selection of its encoder proposals by a greedy box suppression in
native score order: ``models/transformer.py`` calls ``select_diverse_proposals`` when the detector is built with
``proposal_iou_threshold`` (the inference pipeline passes ``TAU``). Training always uses the native top-k.
"""
from __future__ import annotations

import torch
import torchvision
from torch import Tensor

TAU = 0.8          # suppression IoU


def select_diverse_proposals(
    base_scores: Tensor,
    boxes: Tensor,
    valid_mask: Tensor,
    topk: int,
    iou_threshold: float,
) -> Tensor:
    """Proposal selection (P): greedy box suppression in native score order, exactly ``topk`` kept per image.

    Per image, the scores are masked to -inf outside ``valid_mask``; the finite-score proposals are suppressed with
    ``torchvision.ops.nms`` at ``iou_threshold`` on their predicted boxes (cxcywh -> xyxy); the first ``topk`` survivors
    (score-descending) are kept and, if fewer survive, filled with the native top-k proposals not already chosen, in
    native order.

    Args:
        base_scores: [B, N] proposal scores (max over the classes of the encoder class logits).
        boxes: [B, N, 4] predicted proposal boxes, normalised cxcywh.
        valid_mask: [B, N] bool, False for padding / invalid proposals.
        topk: number of proposals to select.
        iou_threshold: suppression IoU (tau).

    Returns:
        [B, topk] int64 proposal indices.
    """
    chosen_all = []
    for b in range(base_scores.shape[0]):
        s = base_scores[b].masked_fill(~valid_mask[b], float("-inf"))
        native = torch.topk(s, topk).indices
        idx = torch.nonzero(torch.isfinite(s)).flatten()
        cx, cy, w, h = boxes[b, idx].float().unbind(-1)
        xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
        keep = torchvision.ops.nms(xyxy, s[idx].float(), float(iou_threshold))  # score-descending
        chosen = idx[keep][:topk]
        if chosen.numel() < topk:  # fill in native order
            extra = native[~torch.isin(native, chosen)][: topk - chosen.numel()]
            chosen = torch.cat([chosen, extra])
        chosen_all.append(chosen)
    return torch.stack(chosen_all)
