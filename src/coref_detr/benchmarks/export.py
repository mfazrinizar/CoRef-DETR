# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# Modified from RF-DETR (export/_onnx/exporter.py: export_onnx; models/lwdetr.py: LWDETR.forward_export): the same
# torch.onnx.export settings and output names for the single artifact; the detector split into two graphs around the
# proposal selection (P); the DGC front as an exact resampling matrix; refiner and crop-encoder exports added.
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
"""ONNX export of the networks that the latency benchmark runs as TensorRT engines (opset 17, fixed input shapes).

Pipeline engines (end-to-end latency). P is an NMS-based selection with a data-dependent number of survivors, which a
single engine cannot hold exactly, so the detector is split where P sits:

    engine A   image (model frame, 576 or 384 px) -> projector feature, its position encoding, and what P reads (the
               encoder-proposal scores, the encoder memory after enc_output + LayerNorm, the proposals)
    P          the released selection (post_training/proposals.py) in PyTorch on the GPU, between the engines
    engine B   projector feature + the indices chosen by P -> the class logits of the last two decoder layers (for L)
               and the last layer's mask logits; the position-encoding input is unused by the decoder and is pruned

Single artifact (engine-only latency, trtexec): the detector's export path (``LWDETR.forward_export``, RF-DETR's export
semantics) - no padding mask, the native top-k proposals (P off), and the box, class and mask heads on the last decoder
layer only ("dets", "labels", "masks"). The CUDA-event ("SAB") columns time the eager forward instead (``eager=True``):
the same outputs, with the padding mask and the heads of every decoder layer in the graph.

The DGC front (antialiased bilinear 576 -> 384) has no opset-17 equivalent; it is exported as its exact separable
resampling matrix (two matrix products), which differs from F.interpolate(antialias=True) by float rounding only.
The refiner is exported without its input assembly and residual (x [N, 5, 32, 32] -> head(body(x)), dynamic N); the
crop encoder with its pooling ([CLS, mean patch token]) at a fixed batch of three 224-px crops, with the position
embedding precomputed at 224 px.
"""
from __future__ import annotations

import contextlib
import inspect
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..models.misc import NestedTensor
from ..models.transformer import gen_encoder_output_proposals

OPSET = 17
SEED = 336                                    # example inputs for tracing (values do not enter the graph)


def require_onnx():
    """torch.onnx.export needs the onnx package (recent PyTorch versions)."""
    from .engines import MissingDependency
    try:
        import onnx  # noqa: F401
    except ImportError as e:
        raise MissingDependency("ONNX export needs the onnx package: pip install -e \".[benchmark]\"") from e


def export_onnx(module: nn.Module, args: tuple, path, input_names: list[str], output_names: list[str],
                dynamic_axes: dict | None = None) -> Path:
    """torch.onnx.export with RF-DETR's settings (opset 17, constant folding, parameters as initializers, the
    TorchScript exporter)."""
    require_onnx()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with torch.no_grad(), warnings.catch_warnings():
        # the shapes are fixed by design: the tracer's notes on shape-dependent Python values do not apply
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export", category=DeprecationWarning)
        torch.onnx.export(module, args, str(path), export_params=True, keep_initializers_as_inputs=False,
                          do_constant_folding=True, opset_version=OPSET, input_names=input_names,
                          output_names=output_names, dynamic_axes=dynamic_axes, **kw)
    return path


# ------------------------------------------------------------------------------------------------- the DGC front
def aa_resample_matrix(n_in: int, n_out: int) -> np.ndarray:
    """PyTorch's antialiased bilinear resampling (triangle filter of support = scale, align_corners=False) of one axis
    as an [n_out, n_in] matrix."""
    scale = n_in / n_out
    support = max(scale, 1.0)
    w = np.zeros((n_out, n_in), dtype=np.float64)
    j = np.arange(n_in)
    for i in range(n_out):
        center = (i + 0.5) * scale
        t = 1.0 - np.abs((j + 0.5) - center) / support
        t[t < 0] = 0.0
        w[i] = t / t.sum()
    return w


@contextlib.contextmanager
def matrix_front(model: nn.Module):
    """Within the block, the DGC detector's input resampling (frame -> encoder side) is the exact resampling matrix
    instead of F.interpolate(antialias=True); no effect on detectors without the front."""
    enc = model.backbone[0].encoder
    side = getattr(enc, "input_side", None)
    if side is None:
        yield
        return
    frame = int(model.frame)
    dev = next(model.parameters()).device
    A = torch.from_numpy(aa_resample_matrix(frame, side).astype(np.float32)).to(dev)
    original = type(enc).forward

    def forward(x, _enc=enc, _A=A, _side=side):
        if x.shape[-1] != _side or x.shape[-2] != _side:
            x = torch.einsum("oh,bchw,pw->bcop", _A, x, _A)
        return original(_enc, x)
    enc.forward = forward
    try:
        yield
    finally:
        del enc.forward


@contextlib.contextmanager
def native_topk(model: nn.Module):
    """Within the block, the detector uses the native top-k encoder proposals (P off)."""
    tr = model.transformer
    held = tr.proposal_iou_threshold
    tr.proposal_iou_threshold = None
    try:
        yield
    finally:
        tr.proposal_iou_threshold = held


def unpadded(image: torch.Tensor) -> NestedTensor:
    """The image with an all-false padding mask: what nested_tensor_from_tensor_list returns for a batch of equal-size
    images, built without its in-place copy into a zero tensor, which tracing would fold into a constant."""
    return NestedTensor(image, torch.zeros((image.shape[0], image.shape[2], image.shape[3]), dtype=torch.bool,
                                           device=image.device))


# ------------------------------------------------------------------------------------------------- engines A and B
class DetectorFront(nn.Module):
    """Engine A: Transformer.forward up to the proposal selection, group 0, one feature level, no padding."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor):
        m, tr = self.model, self.model.transformer
        feats, poss = m.backbone(unpadded(image))
        src, mask = feats[0].decompose()
        memory = src.flatten(2).transpose(1, 2)
        output_memory, proposals = gen_encoder_output_proposals(
            memory, mask.flatten(1), [(int(src.shape[2]), int(src.shape[3]))], unsigmoid=not tr.bbox_reparam)
        g = tr.active_group_indices()[0]
        om = tr.enc_output_norm[g](tr.enc_output[g](output_memory))
        scores = tr.enc_out_class_embed[g](om).max(-1)[0]
        return src, poss[0], scores, om, proposals


class DetectorHeads(nn.Module):
    """Engine B: Transformer.forward with P's choice given (an input), then the class head of every decoder layer and
    the mask head; returns the class logits of the last two layers and the last layer's mask logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        if model.transformer.proposal_iou_threshold is None:
            raise ValueError("engine B takes P's indices: load the detector with proposal selection")
        self.model = model

    def forward(self, src: torch.Tensor, pos: torch.Tensor, idx: torch.Tensor):
        m, tr = self.model, self.model.transformer
        mask = torch.zeros((src.shape[0], src.shape[2], src.shape[3]), dtype=torch.bool, device=src.device)
        tr._select_diverse_proposals = lambda *args, **kwargs: idx          # P's choice instead of P
        try:
            start = m.inference_group_index * m.num_queries
            rw = m.refpoint_embed.weight[start:start + m.num_queries]
            qw = m.query_feat.weight[start:start + m.num_queries]
            hs, _, _, _ = tr([src], [mask], [pos], rw, qw)
        finally:
            del tr._select_diverse_proposals
        cls = m.class_embed(hs)
        masks = m.segmentation_head(src, hs, (int(m.frame), int(m.frame)))
        return cls[-2], cls[-1], masks[-1]


def select_proposals(model: nn.Module, scores: torch.Tensor, memory: torch.Tensor, proposals: torch.Tensor):
    """P on engine A's outputs: the detector's own selection (box head of group 0, then select_diverse_proposals)."""
    tr = model.transformer
    g = tr.active_group_indices()[0]
    valid = torch.isfinite(proposals).all(dim=-1)
    topk = min(int(tr.num_queries), int(scores.shape[1]))
    return tr._select_diverse_proposals(scores, memory, proposals, valid, topk, g)


def detect_split(model: nn.Module, x: torch.Tensor, matrix: bool = False):
    """A -> P -> B in PyTorch: ([class logits of the last two layers], last-layer mask logits). With ``matrix`` the DGC
    front is the export-safe matrix; otherwise the result equals the eager forward."""
    with contextlib.ExitStack() as stack:
        if matrix:
            stack.enter_context(matrix_front(model))
        src, pos, scores, om, props = DetectorFront(model)(x)
        idx = select_proposals(model, scores, om, props)
        l3, l4, masks = DetectorHeads(model)(src, pos, idx)
    return [l3, l4], masks


def export_detector(model: nn.Module, out_dir, name: str) -> dict:
    """ONNX of engines A and B for one detector (``model`` in eval mode, with P): <name>_A.onnx, <name>_B.onnx."""
    out_dir = Path(out_dir)
    dev = next(model.parameters()).device
    frame = int(model.frame)
    g = torch.Generator(device=dev).manual_seed(SEED)
    x = torch.randn(1, 3, frame, frame, device=dev, generator=g)
    fa, fb = out_dir / f"{name}_A.onnx", out_dir / f"{name}_B.onnx"
    t0 = time.monotonic()
    with matrix_front(model), torch.no_grad():
        front, heads = DetectorFront(model).eval(), DetectorHeads(model).eval()
        src, pos, scores, om, props = front(x)
        idx = select_proposals(model, scores, om, props)
        export_onnx(front, (x,), fa, ["image"], ["src", "pos", "scores", "memory", "proposals"])
        export_onnx(heads, (src, pos, idx), fb, ["src", "pos", "idx"], ["logits3", "logits4", "masks"])
    return {"A": str(fa), "B": str(fb), "frame": frame, "seconds": time.monotonic() - t0,
            "A_mb": fa.stat().st_size / 2**20, "B_mb": fb.stat().st_size / 2**20}


# ------------------------------------------------------------------------------------------------- single artifact
class SingleArtifact(nn.Module):
    """The detector as one network: boxes, class logits and masks of the last decoder layer, through the export path
    (``LWDETR.forward_export``) or, with ``eager``, through the eager forward with an all-false padding mask."""

    def __init__(self, model: nn.Module, eager: bool = False):
        super().__init__()
        self.model, self.eager = model, eager

    def forward(self, x: torch.Tensor):
        if not self.eager:
            return self.model.forward_export(x)
        out = self.model(unpadded(x))
        return out["pred_boxes"], out["pred_logits"], out["pred_masks"]


def export_single(model: nn.Module, path, eager: bool = False) -> dict:
    """ONNX of the single artifact (input "input" [1, 3, frame, frame]; outputs "dets", "labels", "masks") with the
    native top-k proposals and the DGC front as its matrix: the export path, the network that ``trtexec`` times
    (Supplementary Table S1 (b), trtexec column); with ``eager``, the eager forward, the network of the CUDA-event
    ("SAB") columns."""
    dev = next(model.parameters()).device
    frame = int(model.frame)
    x = torch.randn(1, 3, frame, frame, device=dev, generator=torch.Generator(device=dev).manual_seed(SEED))
    t0 = time.monotonic()
    with matrix_front(model), native_topk(model):
        path = export_onnx(SingleArtifact(model, eager).eval(), (x,), path, ["input"], ["dets", "labels", "masks"])
    return {"onnx": str(path), "frame": frame, "eager": eager, "seconds": time.monotonic() - t0,
            "mb": path.stat().st_size / 2**20}


# ------------------------------------------------------------------------------------------------- refiner, encoder
class RefinerCore(nn.Module):
    """The boundary refiner without its input assembly and residual: x [N, 5, 32, 32] -> head(body(x))."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.body, self.head = net.body, net.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def export_refiner(net: nn.Module, path, batch: int = 256) -> Path:
    """ONNX of the refiner core with a dynamic batch ("x" -> "delta")."""
    dev = next(net.parameters()).device
    x = torch.randn(batch, 5, 32, 32, device=dev, generator=torch.Generator(device=dev).manual_seed(SEED))
    return export_onnx(RefinerCore(net).eval(), (x,), path, ["x"], ["delta"],
                       dynamic_axes={"x": {0: "n"}, "delta": {0: "n"}})


class EncoderCore(nn.Module):
    """The crop encoder with CPC's pooling: crops [n, 3, 224, 224] -> [CLS, mean patch token] [n, 2 d]."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)


@contextlib.contextmanager
def fixed_position_embedding(encoder: nn.Module, side: int):
    """Within the block, the encoder's interpolated position embedding is its eager value at ``side`` px (computed
    now, outside any trace)."""
    emb = encoder.embeddings
    ps = int(emb.patch_size)
    dummy = torch.zeros(1, (side // ps) ** 2 + 1, emb.position_embeddings.shape[-1],
                        device=emb.position_embeddings.device, dtype=emb.position_embeddings.dtype)
    with torch.no_grad():
        pe = emb.interpolate_pos_encoding(dummy, side, side).detach().clone()
    emb.interpolate_pos_encoding = lambda embeddings, height, width, _pe=pe: _pe
    try:
        yield
    finally:
        del emb.interpolate_pos_encoding


def export_encoder(encoder: nn.Module, path, batch: int = 3, crop: int = 224) -> Path:
    """ONNX of the crop encoder at a fixed batch ("pixels" -> "feats"), in the encoder's dtype (FP16 on the GPU, as
    the pipeline runs it)."""
    p = next(encoder.parameters())
    x = torch.randn(batch, 3, crop, crop, device=p.device, generator=torch.Generator(device=p.device).manual_seed(SEED))
    with fixed_position_embedding(encoder, crop):
        return export_onnx(EncoderCore(encoder).eval(), (x.to(p.dtype),), path, ["pixels"], ["feats"])
