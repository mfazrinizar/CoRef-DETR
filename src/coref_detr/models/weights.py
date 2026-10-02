# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (models/weights.py): load_pretrain_weights for the three detectors (class-head tiling, per-group query slicing, position-embedding interpolation); no download, LoRA, keypoint or pyramid-migration paths.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Initialisation from the COCO-pretrained RF-DETR-Seg Small checkpoint, as RF-DETR's ``load_pretrain_weights`` does
when ``num_classes`` is set explicitly (always the case for these detectors)."""
from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

# The checkpoint RF-DETR downloads as ~/.roboflow/models/rf-detr-seg-small.pt (assets/model_weights.py).
PRETRAINED_FILENAME = "rf-detr-seg-small.pt"
PRETRAINED_URL = "https://storage.googleapis.com/rfdetr/rf-detr-seg-s-ft.pth"
PRETRAINED_MD5 = "0a2a3006381d0c42853907e700eadd08"

_PE_KEY_SUFFIX = "embeddings.position_embeddings"
# Query-related parameters that LWDETR packs as nn.Embedding(num_queries * group_detr, ...).
_QUERY_PARAM_SUFFIXES: tuple[str, ...] = ("refpoint_embed.weight", "query_feat.weight")
_PATCH_PROJECTION_KEY = "backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight"


def _ckpt_args_get(args: Any, field: str, default: Any = None) -> Any:
    """A field of checkpoint ``"args"`` (a dict in new checkpoints, a namespace in legacy ones)."""
    if isinstance(args, dict):
        return args.get(field, default)
    return getattr(args, field, default)


def _is_class_head_key(key: str) -> bool:
    if key in ("class_embed.weight", "class_embed.bias"):
        return True
    parts = key.split(".")
    return (len(parts) == 4 and parts[0] == "transformer" and parts[1] == "enc_out_class_embed"
            and parts[3] in ("weight", "bias"))


def _resize_rows(tensor: torch.Tensor, num_rows: int) -> torch.Tensor:
    """First ``num_rows`` rows of the rows tiled ceil(num_rows / rows) times (RF-DETR's ``_resize_linear``)."""
    num_repeats = int(math.ceil(num_rows / tensor.shape[0]))
    return tensor.detach().repeat(num_repeats, *([1] * (tensor.dim() - 1)))[:num_rows]


def _slice_query_param_per_group(
    tensor: torch.Tensor,
    ckpt_num_queries: int,
    ckpt_group_detr: int,
    target_num_queries: int,
    target_group_detr: int,
) -> torch.Tensor:
    """Slice a ``refpoint_embed`` / ``query_feat`` weight preserving per-group structure.

    Group ``g`` occupies rows ``[g * num_queries, (g + 1) * num_queries)``. A ``num_queries`` decrease keeps the first
    ``target_num_queries`` rows of each retained group; a ``group_detr`` decrease drops tail groups; an expansion
    returns the ``min(target, ckpt)`` sub-tensor (``load_state_dict`` then rejects the shape). When the tensor's rows
    disagree with ``ckpt_num_queries * ckpt_group_detr``, falls back to the flat slice.
    """
    if ckpt_num_queries <= 0 or ckpt_group_detr <= 0 or target_num_queries <= 0 or target_group_detr <= 0:
        raise ValueError(
            f"_slice_query_param_per_group: all dimension args must be positive; "
            f"got ckpt_num_queries={ckpt_num_queries}, ckpt_group_detr={ckpt_group_detr}, "
            f"target_num_queries={target_num_queries}, target_group_detr={target_group_detr}."
        )

    expected_total = ckpt_num_queries * ckpt_group_detr
    if tensor.shape[0] != expected_total:
        return tensor[: target_num_queries * target_group_detr]

    if target_num_queries == ckpt_num_queries and target_group_detr == ckpt_group_detr:
        return tensor

    keep_groups = min(target_group_detr, ckpt_group_detr)
    keep_per_group = min(target_num_queries, ckpt_num_queries)
    pieces = [tensor[g * ckpt_num_queries : g * ckpt_num_queries + keep_per_group] for g in range(keep_groups)]
    return torch.cat(pieces, dim=0)


def interpolate_position_embeddings(checkpoint_state: dict, pe_size: int) -> None:
    """Bicubic (antialiased) interpolation, in place, of every DINOv2 position-embedding tensor of
    ``checkpoint_state`` whose patch grid differs from ``pe_size`` x ``pe_size``; the class-token entry is kept."""
    n_target = pe_size * pe_size  # target number of patch tokens

    pe_keys = [k for k in checkpoint_state if k.endswith(_PE_KEY_SUFFIX)]
    for key in pe_keys:
        ckpt_pe = checkpoint_state[key]  # [1, N_src+1, dim]
        n_source = ckpt_pe.shape[1] - 1  # exclude class token
        if n_source == n_target:
            continue  # no mismatch — skip

        h_src = int(math.isqrt(n_source))
        h_tgt = int(math.isqrt(n_target))
        if h_src * h_src != n_source or h_tgt * h_tgt != n_target:
            continue  # not a square grid

        dim = ckpt_pe.shape[-1]
        class_token = ckpt_pe[:, :1]  # [1, 1, dim] — keeps the sequence dimension
        patch_pe = ckpt_pe[:, 1:]  # [1, N_src, dim]

        patch_pe = patch_pe.reshape(1, h_src, h_src, dim).permute(0, 3, 1, 2)  # [1, dim, H, W]
        patch_pe = F.interpolate(
            patch_pe.float(),
            size=(h_tgt, h_tgt),
            mode="bicubic",
            align_corners=False,
            antialias=patch_pe.device.type != "mps",
        ).to(ckpt_pe.dtype)
        patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, n_target, dim)  # [1, N_tgt, dim]

        checkpoint_state[key] = torch.cat([class_token, patch_pe], dim=1)


def _read_checkpoint(path_or_state_dict: Any) -> tuple[dict, Any]:
    """(model state dict, args) of a checkpoint path, a checkpoint dict or a bare state dict."""
    if isinstance(path_or_state_dict, (str, os.PathLike)):
        path = os.fspath(path_or_state_dict)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} not found. The COCO-pretrained RF-DETR-Seg Small checkpoint is {PRETRAINED_URL} "
                f"(md5 {PRETRAINED_MD5}; RF-DETR caches it as ~/.roboflow/models/{PRETRAINED_FILENAME})."
            )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    else:
        checkpoint = path_or_state_dict
    if not isinstance(checkpoint, dict):
        raise TypeError(f"expected a checkpoint dict or a state dict, got {type(checkpoint).__name__}")
    # PyTorch Lightning checkpoints keep the weights in "state_dict" with a "model." prefix (and "_orig_mod." when
    # the model was compiled).
    if "model" not in checkpoint and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        model_state = {}
        for k, v in checkpoint["state_dict"].items():
            if k.startswith("model."):
                stripped = k[len("model."):]
                if stripped.startswith("_orig_mod."):
                    stripped = stripped[len("_orig_mod."):]
                model_state[stripped] = v
        if not model_state:
            raise ValueError("the checkpoint's 'state_dict' has no 'model.'-prefixed keys")
        return model_state, checkpoint.get("args", checkpoint.get("hyper_parameters"))
    if "model" in checkpoint and isinstance(checkpoint["model"], dict):
        return dict(checkpoint["model"]), checkpoint.get("args")
    return dict(checkpoint), None


def load_pretrained(model: nn.Module, path_or_state_dict: Any) -> dict[str, Any]:
    """Initialise a detector (``build_detector``) from an RF-DETR(-Seg) checkpoint, in place, as RF-DETR's
    ``load_pretrain_weights`` does with an explicit ``num_classes``:

    - the class head and the encoder class heads take the checkpoint's first C + 1 rows, tiled when C + 1 exceeds the
      checkpoint's rows (e.g. 159 rows from 91: rows 91-158 copy rows 0-67);
    - ``refpoint_embed`` / ``query_feat`` are sliced per query group when the checkpoint records ``num_queries`` and
      ``group_detr`` in its args, else flat-sliced to num_queries * group_detr rows (the COCO checkpoint has no args);
    - the DINOv2 position embeddings are bicubically interpolated (antialias) to the model's grid when it differs
      (coref_hr: 32 x 32 -> 48 x 48);
    - ``load_state_dict(strict=False)``.

    Args:
        model: the detector to initialise.
        path_or_state_dict: a checkpoint path (e.g. ~/.roboflow/models/rf-detr-seg-small.pt), a checkpoint dict
            ({"model": ..., "args": ...} or Lightning {"state_dict": ...}) or a bare state dict.

    Returns:
        {"loaded": keys copied into the model, "missing": model keys absent from the checkpoint, "unexpected":
        checkpoint keys the model does not have, "class_head_rows": (checkpoint rows, model rows),
        "position_embedding_grid": (checkpoint side, model side)}.
    """
    state, args = _read_checkpoint(path_or_state_dict)

    # Compatibility (RF-DETR's validate_checkpoint_compatibility): patch size and segmentation head.
    model_patch_size = int(model.backbone[0].encoder.patch_size)
    ckpt_patch_size = _ckpt_args_get(args, "patch_size") if args is not None else None
    if ckpt_patch_size is None:
        projection = state.get(_PATCH_PROJECTION_KEY)
        shape = getattr(projection, "shape", None)
        if shape is not None and len(shape) == 4 and shape[2] == shape[3]:
            ckpt_patch_size = int(shape[-1])
    if ckpt_patch_size is not None and int(ckpt_patch_size) != model_patch_size:
        raise ValueError(
            f"The checkpoint was trained with patch_size={ckpt_patch_size}, but the model uses "
            f"patch_size={model_patch_size}."
        )
    ckpt_segmentation_head = _ckpt_args_get(args, "segmentation_head") if args is not None else None
    if ckpt_segmentation_head is not None and bool(ckpt_segmentation_head) != (model.segmentation_head is not None):
        raise ValueError("segmentation head mismatch between the checkpoint and the model")

    # Class heads: the model's C + 1 rows.
    model_rows = int(model.class_embed.out_features)
    ckpt_rows = int(state["class_embed.bias"].shape[0])
    if ckpt_rows != model_rows:
        for key in [k for k in state if _is_class_head_key(k)]:
            state[key] = _resize_rows(state[key], model_rows)

    # Query embeddings: per-group slicing when the checkpoint records num_queries / group_detr.
    ckpt_num_queries = ckpt_group_detr = None
    if args is not None:
        raw_nq, raw_g = _ckpt_args_get(args, "num_queries"), _ckpt_args_get(args, "group_detr")
        try:
            ckpt_num_queries = int(raw_nq) if raw_nq is not None else None
            ckpt_group_detr = int(raw_g) if raw_g is not None else None
        except (TypeError, ValueError):
            ckpt_num_queries = ckpt_group_detr = None
    if (ckpt_num_queries is None) != (ckpt_group_detr is None):  # infer the absent one from the tensor rows
        first = next((k for k in state if any(k.endswith(s) for s in _QUERY_PARAM_SUFFIXES)), None)
        if first is not None:
            n = state[first].shape[0]
            if ckpt_num_queries is not None and ckpt_num_queries > 0 and n % ckpt_num_queries == 0:
                ckpt_group_detr = n // ckpt_num_queries
            elif ckpt_group_detr is not None and ckpt_group_detr > 0 and n % ckpt_group_detr == 0:
                ckpt_num_queries = n // ckpt_group_detr
    target_num_queries, target_group_detr = int(model.num_queries), int(model.group_detr)
    for name in list(state.keys()):
        if any(name.endswith(x) for x in _QUERY_PARAM_SUFFIXES):
            tensor = state[name]
            if ckpt_num_queries is not None and ckpt_group_detr is not None:
                state[name] = _slice_query_param_per_group(
                    tensor, ckpt_num_queries, ckpt_group_detr, target_num_queries, target_group_detr
                )
            else:
                state[name] = tensor[: target_num_queries * target_group_detr]

    # RF-DETR's keypoint-schema buffer has no counterpart here.
    kp_mask = state.pop("_kp_active_mask", None)
    if isinstance(kp_mask, torch.Tensor) and kp_mask.numel():
        raise ValueError("the checkpoint has a keypoint head (non-empty _kp_active_mask)")

    # Position embeddings to the model's grid.
    model_pe = model.backbone[0].encoder.encoder.embeddings.position_embeddings
    model_side = int(math.isqrt(model_pe.shape[1] - 1))
    ckpt_pe = next((v for k, v in state.items() if k.endswith(_PE_KEY_SUFFIX)), None)
    ckpt_side = int(math.isqrt(ckpt_pe.shape[1] - 1)) if ckpt_pe is not None else None
    interpolate_position_embeddings(state, model_side)

    incompatible = model.load_state_dict(state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    unexpected_set = set(unexpected)
    return {
        "loaded": [k for k in state if k not in unexpected_set],
        "missing": list(incompatible.missing_keys),
        "unexpected": unexpected,
        "class_head_rows": (ckpt_rows, model_rows),
        "position_embedding_grid": (ckpt_side, model_side),
    }
