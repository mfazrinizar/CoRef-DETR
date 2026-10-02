# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR's dinov2_with_windowed_attn.py and dinov2.py: rewritten as plain PyTorch modules (no
# transformers dependency) with the same parameter names and numerics; a single-window (global) mode for the DGC
# detector; a plain DINOv2 encoder for the crop-probe category branch.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from HuggingFace Transformers (https://github.com/huggingface/transformers)
# Copyright 2022 The HuggingFace Team. All rights reserved.        (pytorch_utils.py)
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.   (backbone_utils.py)
# Copyright 2024 Meta Inc. and the HuggingFace Inc. team. All rights reserved. (DINOv2)
# Licensed under the Apache License, Version 2.0
# ------------------------------------------------------------------------
"""DINOv2 vision transformers in plain PyTorch.

``WindowedDinov2`` is RF-DETR's windowed DINOv2 backbone (patch embeddings, CLS token, interpolated position
embeddings, pre-norm blocks with layer scale; blocks outside ``window_block_indexes`` attend across all windows) and
returns layer-normalised feature maps of the requested blocks. ``Dinov2Encoder`` is the plain DINOv2 model whose
``last_hidden_state`` (after the final LayerNorm) the crop-probe category branch reads. The interpolation of the
position embeddings is adapted from https://github.com/facebookresearch/dino and
https://github.com/facebookresearch/dinov2.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CONFIGS = {  # facebook/dinov2-{small,base}
    "small": dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, mlp_ratio=4, layer_norm_eps=1e-6,
                  image_size=518, patch_size=14, layerscale_value=1.0),
    "base": dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, mlp_ratio=4, layer_norm_eps=1e-6,
                 image_size=518, patch_size=14, layerscale_value=1.0),
}
DINOV2_BASE_URL = ("https://huggingface.co/facebook/dinov2-base/resolve/"
                   "f9e44c814b77203eaa57a6bdbbd535f21ede1415/model.safetensors")


class PatchEmbeddings(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, image_size: int, num_channels: int = 3):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.projection = nn.Conv2d(num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.projection(pixel_values).flatten(2).transpose(1, 2)


class Embeddings(nn.Module):
    """CLS token, mask token (unused at inference, kept for the parameter layout), position and patch embeddings,
    and, with ``num_windows > 1``, the split of the patch tokens into windows (each window gets the CLS token)."""

    def __init__(self, hidden_size: int, patch_size: int, image_size: int, num_windows: int = 1,
                 antialias: bool = True):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.mask_token = nn.Parameter(torch.zeros(1, hidden_size))
        self.patch_embeddings = PatchEmbeddings(hidden_size, patch_size, image_size)
        self.position_embeddings = nn.Parameter(torch.randn(1, self.patch_embeddings.num_patches + 1, hidden_size))
        self.patch_size = patch_size
        self.num_windows = num_windows
        self.antialias = antialias              # RF-DETR's backbone: True; transformers' Dinov2Model: False

    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1
        if num_patches == num_positions and height == width:
            return self.position_embeddings
        class_pos_embed = self.position_embeddings[:, :1]
        patch_pos_embed = self.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]
        height, width = height // self.patch_size, width // self.patch_size
        side = int(num_positions ** 0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, side, side, dim).permute(0, 3, 1, 2)
        target_dtype = patch_pos_embed.dtype
        kw = {"antialias": patch_pos_embed.device.type != "mps"} if self.antialias else {}
        patch_pos_embed = F.interpolate(patch_pos_embed.to(torch.float32), size=(int(height), int(width)),
                                        mode="bicubic", align_corners=False, **kw).to(dtype=target_dtype)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = pixel_values.shape
        divisor = self.patch_size * self.num_windows
        if height % divisor or width % divisor:
            raise ValueError(f"input {height}x{width} must be divisible by patch_size * num_windows = {divisor}")
        embeddings = self.patch_embeddings(pixel_values.to(dtype=self.patch_embeddings.projection.weight.dtype))
        embeddings = torch.cat((self.cls_token.expand(batch_size, -1, -1), embeddings), dim=1)
        embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)
        if self.num_windows > 1:
            nh, nw, nwin = height // self.patch_size, width // self.patch_size, self.num_windows
            cls = embeddings[:, :1]
            pix = embeddings[:, 1:].view(batch_size, nh, nw, -1)
            pix = pix.reshape(batch_size * nwin, nh // nwin, nwin, nw // nwin, -1).permute(0, 2, 1, 3, 4)
            pix = pix.reshape(batch_size * nwin ** 2, (nh // nwin) * (nw // nwin), -1)
            embeddings = torch.cat((cls.repeat(nwin ** 2, 1, 1), pix), dim=1)
        return embeddings


class SelfAttention(nn.Module):
    """Multi-head self-attention. ``scale``: the attention scale as a constant (the plain DINOv2 model, as transformers'
    Dinov2Model: head_size ** -0.5); ``None`` lets scaled_dot_product_attention derive it from the head size (the
    windowed backbone, as RF-DETR's)."""

    def __init__(self, hidden_size: int, num_heads: int, sdpa: bool = True, scale: float | None = None):
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.sdpa = sdpa
        self.scale = scale

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)).permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self._heads(self.query(hidden_states))
        k = self._heads(self.key(hidden_states))
        v = self._heads(self.value(hidden_states))
        if self.sdpa:
            ctx = F.scaled_dot_product_attention(q, k, v, None, 0.0, is_causal=False, scale=self.scale)
        else:
            att = torch.matmul(q, k.transpose(-1, -2))
            att = att / math.sqrt(self.attention_head_size) if self.scale is None else att * self.scale
            ctx = torch.matmul(att.softmax(dim=-1), v)
        ctx = ctx.permute(0, 2, 1, 3).contiguous()
        return ctx.view(ctx.size()[:-2] + (self.num_attention_heads * self.attention_head_size,))


class SelfOutput(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.dense(hidden_states)


class Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sdpa: bool = True, scale: float | None = None):
        super().__init__()
        self.attention = SelfAttention(hidden_size, num_heads, sdpa, scale)
        self.output = SelfOutput(hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output(self.attention(hidden_states))


class LayerScale(nn.Module):
    def __init__(self, hidden_size: int, value: float = 1.0):
        super().__init__()
        self.lambda1 = nn.Parameter(value * torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.drop_prob = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        mask = (keep + torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device)).floor_()
        return x.div(keep) * mask


class MLP(nn.Module):
    def __init__(self, hidden_size: int, mlp_ratio: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size * mlp_ratio)
        self.fc2 = nn.Linear(hidden_size * mlp_ratio, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Layer(nn.Module):
    """A pre-norm block. With ``run_full_attention`` the windows of one image are joined for the attention, so the
    block attends globally; everything else stays per window."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: int, eps: float, layerscale: float,
                 num_windows: int = 1, drop_path: float = 0.0, sdpa: bool = True, attn_scale: float | None = None):
        super().__init__()
        self.num_windows = num_windows
        self.norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.attention = Attention(hidden_size, num_heads, sdpa, attn_scale)
        self.layer_scale1 = LayerScale(hidden_size, layerscale)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = MLP(hidden_size, mlp_ratio)
        self.layer_scale2 = LayerScale(hidden_size, layerscale)

    def forward(self, hidden_states: torch.Tensor, run_full_attention: bool = False) -> torch.Tensor:
        shortcut = hidden_states
        if run_full_attention:
            bw, tpw, c = hidden_states.shape
            w2 = self.num_windows ** 2
            hidden_states = hidden_states.view(bw // w2, w2 * tpw, c)
        attention_output = self.attention(self.norm1(hidden_states))
        if run_full_attention:
            b, t, c = hidden_states.shape
            w2 = self.num_windows ** 2
            attention_output = attention_output.view(b * w2, t // w2, c)
        hidden_states = self.drop_path(self.layer_scale1(attention_output)) + shortcut
        layer_output = self.layer_scale2(self.mlp(self.norm2(hidden_states)))
        return self.drop_path(layer_output) + hidden_states


class Encoder(nn.Module):
    def __init__(self, layers: list[Layer]):
        super().__init__()
        self.layer = nn.ModuleList(layers)


class WindowedDinov2(nn.Module):
    """RF-DETR's windowed DINOv2 backbone. ``out_indexes`` are 1-based block numbers whose outputs are returned (after
    the final LayerNorm, reshaped to [B, C, H / p, W / p]); blocks listed in ``out_indexes`` attend globally, the
    others within ``num_windows`` x ``num_windows`` windows. ``num_windows = 1`` gives global attention in every block."""

    def __init__(self, size: str = "small", out_indexes=(3, 6, 9, 12), patch_size: int = 12,
                 positional_encoding_size: int = 32, num_windows: int = 2, drop_path_rate: float = 0.0,
                 sdpa: bool = True):
        super().__init__()
        cfg = dict(CONFIGS[size])
        self.hidden_size = cfg["hidden_size"]
        self.patch_size = patch_size
        self.num_windows = num_windows
        self.out_indexes = list(out_indexes)
        self.window_block_indexes = [i for i in range(self.out_indexes[-1] + 1) if i not in self.out_indexes]
        self.embeddings = Embeddings(cfg["hidden_size"], patch_size, positional_encoding_size * patch_size,
                                     num_windows, antialias=True)
        n = cfg["num_hidden_layers"]
        rates = [x.item() for x in torch.linspace(0, drop_path_rate, n)] if drop_path_rate > 0 else [0.0] * n
        self.encoder = Encoder([Layer(cfg["hidden_size"], cfg["num_attention_heads"], cfg["mlp_ratio"],
                                      cfg["layer_norm_eps"], cfg["layerscale_value"], num_windows, rates[i], sdpa)
                                for i in range(n)])
        self.layernorm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])
        self.gradient_checkpointing = False

    def set_num_windows(self, num_windows: int) -> None:
        self.num_windows = num_windows
        self.embeddings.num_windows = num_windows
        for layer in self.encoder.layer:
            layer.num_windows = num_windows

    def forward(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        hidden = self.embeddings(pixel_values)
        states = [hidden]
        for i, layer in enumerate(self.encoder.layer):
            if i > self.out_indexes[-1]:
                break
            full = i not in self.window_block_indexes
            if self.gradient_checkpointing and self.training:
                hidden = torch.utils.checkpoint.checkpoint(layer, hidden, full, use_reentrant=False)
            else:
                hidden = layer(hidden, full)
            states.append(hidden)
        b, _, height, width = pixel_values.shape
        nh, nw = height // self.patch_size, width // self.patch_size
        out = []
        for idx in self.out_indexes:
            h = self.layernorm(states[idx])[:, 1:]
            if self.num_windows > 1:
                w = self.num_windows
                bw, tpw, c = h.shape
                h = h.reshape(bw // w ** 2, w ** 2 * tpw, c)
                h = h.reshape((bw // w ** 2) * w, w, nh // w, nw // w, c).permute(0, 2, 1, 3, 4)
            out.append(h.reshape(b, nh, nw, -1).permute(0, 3, 1, 2).contiguous())
        return out


class Dinov2Encoder(nn.Module):
    """The plain DINOv2 model (transformers' Dinov2Model layout); ``forward`` returns the last hidden state."""

    def __init__(self, size: str = "base", sdpa: bool = True):
        super().__init__()
        cfg = CONFIGS[size]
        self.embeddings = Embeddings(cfg["hidden_size"], cfg["patch_size"], cfg["image_size"], 1, antialias=False)
        scale = (cfg["hidden_size"] // cfg["num_attention_heads"]) ** -0.5          # a Python float, as transformers
        self.encoder = Encoder([Layer(cfg["hidden_size"], cfg["num_attention_heads"], cfg["mlp_ratio"],
                                      cfg["layer_norm_eps"], cfg["layerscale_value"], 1, 0.0, sdpa, scale)
                                for _ in range(cfg["num_hidden_layers"])])
        self.layernorm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden = self.embeddings(pixel_values)
        for layer in self.encoder.layer:
            hidden = layer(hidden)
        return self.layernorm(hidden)


def load_safetensors(path) -> dict[str, torch.Tensor]:
    """A minimal reader of the safetensors format (8-byte header length, JSON header, raw little-endian data)."""
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        out[k] = torch.frombuffer(bytearray(data[s:e]), dtype=dtypes[v["dtype"]]).reshape(v["shape"]).clone()
    return out


def dinov2_base(weights=None, cache_dir="weights", device="cpu") -> Dinov2Encoder:
    """DINOv2-B (facebook/dinov2-base at a pinned revision), downloaded once into ``cache_dir`` unless ``weights`` is
    given."""
    path = Path(weights) if weights else Path(cache_dir) / "dinov2-base.safetensors"
    if not path.exists():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading DINOv2-B to {path}", flush=True)
        urllib.request.urlretrieve(DINOV2_BASE_URL, path)
    model = Dinov2Encoder("base")
    model.load_state_dict(load_safetensors(path))
    return model.to(device).eval()
