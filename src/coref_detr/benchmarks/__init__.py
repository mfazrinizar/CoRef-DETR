# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Latency measurement as in the paper (docs/benchmark.md; command line: coref-detr-benchmark).

    protocol      the shared latency protocol: image lists, warm-up, timed passes, statistics, NVML clock monitor,
                  optional clock lock, ResNet-50 anchor, environment capture
    pipeline      CoRef-DETR / CoRef-DETR-HR end to end as timed in the paper (TensorRT engines + GPU kernels), with a
                  PyTorch reference path
    export        ONNX export: the detector split around P (engines A and B), the single artifact (trtexec), the
                  refiner and the crop encoder
    engines       TensorRT engines: building, running (CUDA graphs), timing alone (CUDA events, trtexec)
    kernels       the Triton kernels after the detector (windowed masks, PBR, Q, run-length output, CPC crops)
    postprocess   their host-side helpers

TensorRT, onnx and Triton are optional: the modules that need them import them on use (pip install -e ".[benchmark]").
"""
from __future__ import annotations

__all__ = ["RealTimePipeline", "time_images", "summary", "read_rgb"]


def __getattr__(name: str):
    if name == "RealTimePipeline":
        from .pipeline import RealTimePipeline
        return RealTimePipeline
    if name in ("time_images", "summary", "read_rgb"):
        from . import protocol
        return getattr(protocol, name)
    raise AttributeError(f"module 'coref_detr.benchmarks' has no attribute {name!r}")
