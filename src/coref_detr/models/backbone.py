# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (models/backbone/backbone.py, models/backbone/dinov2.py, models/backbone/__init__.py): plain-PyTorch windowed DINOv2, the DGC input front, no LoRA/dual projector.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Copied from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
"""Backbone modules: the windowed DINOv2 encoder, the multi-scale projector and the position encoding.

The DGC detector (``coref``) keeps the whole model on its input frame but resamples the encoder input: the wrapper
first applies an antialiased bilinear resize of the (already normalised) image to ``input_side`` and the encoder runs
with ``num_windows = 1`` (global attention in every block). No parameters are added.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .dinov2 import WindowedDinov2
from .misc import NestedTensor
from .position_encoding import build_position_encoding
from .projector import MultiScaleProjector

__all__ = ["Backbone", "DinoV2", "Joiner", "build_backbone"]

size_to_width = {
    "tiny": 192,
    "small": 384,
    "base": 768,
    "large": 1024,
}


class DinoV2(nn.Module):
    """RF-DETR's DINOv2 wrapper: returns the LayerNorm-ed feature maps of ``out_feature_indexes`` (1-based blocks).

    ``input_side`` (DGC front): when set, an input whose spatial size differs is first resized to
    ``(input_side, input_side)`` with ``F.interpolate(mode="bilinear", align_corners=False, antialias=True)``.
    """

    def __init__(
        self,
        size: str = "small",
        out_feature_indexes: Sequence[int] = (3, 6, 9, 12),
        patch_size: int = 12,
        num_windows: int = 2,
        positional_encoding_size: int = 32,
        drop_path_rate: float = 0.0,
        gradient_checkpointing: bool = False,
        input_side: int | None = None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_windows = num_windows
        self.input_side = None if input_side is None else int(input_side)
        self.encoder = WindowedDinov2(
            size=size,
            out_indexes=tuple(out_feature_indexes),
            patch_size=patch_size,
            positional_encoding_size=positional_encoding_size,
            num_windows=num_windows,
            drop_path_rate=drop_path_rate,
        )
        self.encoder.gradient_checkpointing = gradient_checkpointing
        self._out_feature_channels = [size_to_width[size]] * len(out_feature_indexes)

    def set_num_windows(self, num_windows: int) -> None:
        """Attention windows per side (1 = global attention in every block); no parameter depends on it."""
        self.num_windows = num_windows
        self.encoder.set_num_windows(num_windows)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.input_side is not None and (x.shape[-1] != self.input_side or x.shape[-2] != self.input_side):
            x = F.interpolate(x, size=(self.input_side, self.input_side), mode="bilinear", align_corners=False,
                              antialias=True)
        block_size = self.patch_size * self.num_windows
        assert x.shape[2] % block_size == 0 and x.shape[3] % block_size == 0, (
            f"Backbone requires input shape to be divisible by {block_size}, but got {x.shape}"
        )
        return list(self.encoder(x))


class Backbone(nn.Module):
    """backbone."""

    def __init__(
        self,
        name: str = "dinov2_windowed_small",
        out_channels: int = 256,
        out_feature_indexes: Sequence[int] = (3, 6, 9, 12),
        projector_scale: Sequence[str] = ("P4",),
        layer_norm: bool = True,
        patch_size: int = 12,
        num_windows: int = 2,
        positional_encoding_size: int = 32,
        drop_path: float = 0.0,
        gradient_checkpointing: bool = False,
        freeze_encoder: bool = False,
        encoder_input_side: int | None = None,
    ) -> None:
        super().__init__()
        # name: "dinov2_windowed_<size>"; register tokens and the non-windowed (hub) encoder are not supported here
        name_parts = name.split("_")
        assert name_parts[0] == "dinov2"
        if "registers" in name_parts:
            raise ValueError("DINOv2 with register tokens is not supported")
        if "windowed" not in name_parts:
            raise ValueError("only the windowed DINOv2 encoder is supported")
        name_parts.remove("windowed")
        assert len(name_parts) == 2, "name should be dinov2, then windowed, then the size"
        self.encoder = DinoV2(
            size=name_parts[-1],
            out_feature_indexes=out_feature_indexes,
            patch_size=patch_size,
            num_windows=num_windows,
            positional_encoding_size=positional_encoding_size,
            drop_path_rate=drop_path,
            gradient_checkpointing=gradient_checkpointing,
            input_side=encoder_input_side,
        )
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.projector_scale = list(projector_scale)
        assert len(self.projector_scale) > 0
        assert sorted(self.projector_scale) == self.projector_scale, (
            "only support projector scale P3/P4/P5/P6 in ascending order."
        )
        level2scalefactor = dict(P3=2.0, P4=1.0, P5=0.5, P6=0.25)
        scale_factors = [level2scalefactor[lvl] for lvl in self.projector_scale]

        self.projector = MultiScaleProjector(
            in_channels=self.encoder._out_feature_channels,
            out_channels=out_channels,
            scale_factors=scale_factors,
            layer_norm=layer_norm,
        )

    def forward(self, tensor_list: NestedTensor) -> list[NestedTensor]:
        raw_feats = self.encoder(tensor_list.tensors)
        feats = self.projector(raw_feats)
        # x: [(B, C, H, W)]
        out = []
        for feat in feats:
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=feat.shape[-2:]).to(torch.bool)[0]
            out.append(NestedTensor(feat, mask))
        return out

    def forward_export(self, tensors: torch.Tensor) -> list[NestedTensor]:
        """Export path: a plain image batch, no padding; each feature map gets an all-false mask (used only for its
        position encoding)."""
        feats = self.projector(self.encoder(tensors))
        out = []
        for feat in feats:
            b, _, h, w = feat.shape
            out.append(NestedTensor(feat, torch.zeros((b, h, w), dtype=torch.bool, device=feat.device)))
        return out

    def get_named_param_lr_pairs(self, args: Any, prefix: str = "backbone.0") -> dict[str, dict[str, Any]]:
        """Per-parameter learning rate and weight decay of the encoder (layer-wise decay). ``args`` provides
        ``out_feature_indexes``, ``lr_encoder``, ``lr_vit_layer_decay``, ``lr_component_decay`` and ``weight_decay``."""
        num_layers = args.out_feature_indexes[-1] + 1
        backbone_key = "backbone.0.encoder"
        named_param_lr_pairs = {}
        for n, p in self.named_parameters():
            n = prefix + "." + n
            if backbone_key in n and p.requires_grad:
                lr = (
                    args.lr_encoder
                    * get_dinov2_lr_decay_rate(
                        n,
                        lr_decay_rate=args.lr_vit_layer_decay,
                        num_layers=num_layers,
                    )
                    * args.lr_component_decay**2
                )
                wd = args.weight_decay * get_dinov2_weight_decay_rate(n)
                named_param_lr_pairs[n] = {
                    "params": p,
                    "lr": lr,
                    "weight_decay": wd,
                }
        return named_param_lr_pairs


def get_dinov2_lr_decay_rate(name: str, lr_decay_rate: float = 1.0, num_layers: int = 12) -> float:
    """Calculate lr decay rate for different ViT blocks.

    Args:
        name: Parameter name.
        lr_decay_rate: Base lr decay rate.
        num_layers: Number of ViT blocks.

    Returns:
        Lr decay rate for the given parameter.
    """
    layer_id = num_layers + 1
    if name.startswith("backbone"):
        if "embeddings" in name:
            layer_id = 0
        elif ".layer." in name and ".residual." not in name:
            layer_id = int(name[name.find(".layer.") :].split(".")[2]) + 1
    return lr_decay_rate ** (num_layers + 1 - layer_id)


def get_dinov2_weight_decay_rate(name: str, weight_decay_rate: float = 1.0) -> float:
    if (
        ("gamma" in name)
        or ("pos_embed" in name)
        or ("rel_pos" in name)
        or ("bias" in name)
        or ("norm" in name)
        or ("embeddings" in name)
    ):
        weight_decay_rate = 0.0
    return weight_decay_rate


class Joiner(nn.Sequential):
    """backbone[0] = Backbone, backbone[1] = position encoding; returns the feature maps and their encodings."""

    def __init__(self, backbone: Backbone, position_embedding: nn.Module) -> None:
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor) -> tuple[list[NestedTensor], list[torch.Tensor]]:
        x = self[0](tensor_list)
        pos = []
        for x_ in x:
            pos.append(self[1](x_, align_dim_orders=False).to(x_.tensors.dtype))
        return x, pos

    def forward_export(self, tensors: torch.Tensor) -> tuple[list[NestedTensor], list[torch.Tensor]]:
        """Export path: ``Backbone.forward_export``, then the position encodings of its all-false masks."""
        x = self[0].forward_export(tensors)
        pos = []
        for x_ in x:
            pos.append(self[1](x_, align_dim_orders=False).to(x_.tensors.dtype))
        return x, pos


def build_backbone(
    encoder: str,
    out_channels: int,
    out_feature_indexes: Sequence[int],
    projector_scale: Sequence[str],
    hidden_dim: int,
    position_embedding: str,
    layer_norm: bool,
    patch_size: int,
    num_windows: int,
    positional_encoding_size: int,
    drop_path: float = 0.0,
    gradient_checkpointing: bool = False,
    freeze_encoder: bool = False,
    encoder_input_side: int | None = None,
) -> Joiner:
    position_embedding = build_position_encoding(hidden_dim, position_embedding)

    backbone = Backbone(
        encoder,
        out_channels=out_channels,
        out_feature_indexes=out_feature_indexes,
        projector_scale=projector_scale,
        layer_norm=layer_norm,
        patch_size=patch_size,
        num_windows=num_windows,
        positional_encoding_size=positional_encoding_size,
        drop_path=drop_path,
        gradient_checkpointing=gradient_checkpointing,
        freeze_encoder=freeze_encoder,
        encoder_input_side=encoder_input_side,
    )
    return Joiner(backbone, position_embedding)
