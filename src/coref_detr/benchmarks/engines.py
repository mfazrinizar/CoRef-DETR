# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""TensorRT engines: building, running, and timing them alone.

TensorRT is optional: it is imported only inside these functions, and a missing installation raises
MissingDependency (a RuntimeError) that says how to install it. The paper used TensorRT 10.16.1.11 (the Python wheels
tensorrt-cu12, and the trtexec of the same release) on one NVIDIA T4.

Engine-only latency, two ways:
  trtexec   the paper's detector latencies (Supplementary Table S1: 5.67 / 8.36 / 14.06 ms): the single artifact built
            with ``trtexec --fp16`` and run with ``--useCudaGraph --useSpinWait`` for at least 10 s after a 500 ms
            warm-up; the reported number is the median "GPU Compute Time" (``trtexec_commands``, ``run_trtexec``)
  events    CUDA events around the engine execution only, one execution at a time after an idle buffer, the engine
            replayed as a captured CUDA graph (``time_engine``). The paper's SAB columns used the single-artifact
            benchmark code of RF-DETR's authors; this is an independent implementation of its method.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

INSTALL_HINT = ("TensorRT is not installed. Install the benchmark extra (pip install -e \".[benchmark]\"); the paper "
                "used TensorRT 10.16.1.11 (pip install tensorrt-cu12==10.16.1.11).")


class MissingDependency(RuntimeError):
    """An optional dependency of the benchmark (TensorRT, onnx, trtexec) is not available."""


def require_tensorrt():
    try:
        import tensorrt as trt
    except ImportError as e:
        raise MissingDependency(INSTALL_HINT) from e
    return trt


def tensorrt_version() -> str | None:
    try:
        import tensorrt as trt
    except ImportError:
        return None
    return getattr(trt, "__version__", None)


# ------------------------------------------------------------------------------------------------------- building
def build_engine(onnx_path, engine_path, fp16: bool = True, profiles: dict | None = None, workspace_gib: float = 4.0,
                 opt_level: int = 3) -> dict:
    """ONNX -> serialized TensorRT engine with the paper's builder settings: explicit batch, a 4 GiB workspace,
    optimisation level 3, FP16 allowed or not. ``profiles``: {input name: (min, opt, max)} for dynamic inputs."""
    trt = require_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed: {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * (1 << 30)))
    config.builder_optimization_level = opt_level
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if profiles:
        prof = builder.create_optimization_profile()
        for name, (mn, op, mx) in profiles.items():
            prof.set_shape(name, mn, op, mx)
        config.add_optimization_profile(prof)
    t0 = time.monotonic()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT engine build failed for {onnx_path}")
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(blob))
    return {"engine": str(engine_path), "build_s": time.monotonic() - t0, "fp16": fp16, "tensorrt": trt.__version__,
            "mb": engine_path.stat().st_size / 2**20, "layers": network.num_layers}


# ------------------------------------------------------------------------------------------------------- running
class EngineRunner:
    """One engine and one execution context, run on PyTorch's current CUDA stream (no extra synchronisation between
    PyTorch operations and the engine). Inputs are copied into persistent buffers; outputs are PyTorch tensors
    allocated once per input shape and reused by the next call. With ``use_graph`` each input shape is captured once as
    a CUDA graph and replayed, which removes TensorRT's launch overhead."""

    def __init__(self, engine_path, use_graph: bool = True):
        trt = require_tensorrt()
        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot deserialize {engine_path} (built with another TensorRT version or GPU?)")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.use_graph = use_graph
        self._shape, self._out, self._in, self._graphs = None, {}, {}, {}

    def dtype(self, name: str) -> torch.dtype:
        trt = self.trt
        return {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64,
                trt.bool: torch.bool, trt.int8: torch.int8}[self.engine.get_tensor_dtype(name)]

    def input_shape(self, name: str) -> tuple:
        return tuple(self.engine.get_tensor_shape(name))

    def _prepare(self, shapes: dict):
        key = tuple(tuple(shapes[n]) for n in self.inputs)
        if key == self._shape:
            return key
        for n in self.inputs:
            self.context.set_input_shape(n, tuple(shapes[n]))
            if n not in self._in or tuple(self._in[n].shape) != tuple(shapes[n]):
                self._in[n] = torch.empty(tuple(shapes[n]), dtype=self.dtype(n), device="cuda")
            self.context.set_tensor_address(n, self._in[n].data_ptr())
        for n in self.outputs:
            shp = tuple(self.context.get_tensor_shape(n))
            if n not in self._out or tuple(self._out[n].shape) != shp:
                self._out[n] = torch.empty(shp, dtype=self.dtype(n), device="cuda")
            self.context.set_tensor_address(n, self._out[n].data_ptr())
        self._shape = key
        return key

    def execute(self, key) -> None:
        """Run the engine on the bound buffers (CUDA-graph replay when enabled)."""
        stream = torch.cuda.current_stream()
        if self.use_graph:
            g = self._graphs.get(key)
            if g is None:
                for _ in range(2):                                          # warm-up (allocations, lazy init)
                    self.context.execute_async_v3(stream.cuda_stream)
                stream.synchronize()
                g = torch.cuda.CUDAGraph()
                cap = torch.cuda.Stream()
                cap.wait_stream(stream)
                with torch.cuda.graph(g, stream=cap):
                    if not self.context.execute_async_v3(cap.cuda_stream):
                        raise RuntimeError("TensorRT execution failed during graph capture")
                stream.wait_stream(cap)
                self._graphs[key] = g
            g.replay()
        elif not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")

    def __call__(self, **feeds) -> dict:
        """feeds: input name -> CUDA tensor (copied into the engine's input buffers); extra names are ignored, so a
        caller may pass inputs that the exporter pruned. Returns {output name: tensor}, reused by the next call."""
        key = self._prepare({n: tuple(feeds[n].shape) for n in self.inputs})
        for n in self.inputs:
            self._in[n].copy_(feeds[n])
        self.execute(key)
        return self._out

    def run(self, **feeds) -> dict:
        return self(**feeds)


def random_feeds(runner: EngineRunner, dynamic_batch: int = 1024, seed: int = 0) -> dict:
    """Random inputs of an engine's fixed shapes (a dynamic first dimension takes ``dynamic_batch``); integer inputs
    are zeros (e.g. proposal indices)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    feeds = {}
    for n in runner.inputs:
        shape = tuple(dynamic_batch if (i == 0 and s < 0) else s for i, s in enumerate(runner.input_shape(n)))
        dt = runner.dtype(n)
        if dt.is_floating_point:
            feeds[n] = torch.randn(shape, device="cuda", generator=g).to(dt)
        else:
            feeds[n] = torch.zeros(shape, dtype=dt, device="cuda")
    return feeds


def time_engine(runner: EngineRunner, feeds: dict, n: int = 200, warmup: int = 10, buffer_s: float = 0.2) -> dict:
    """Engine-only latency: CUDA events recorded around the engine execution, one execution at a time; ``buffer_s``
    of idle GPU before each timed execution (0 = back to back). Statistics as the end-to-end protocol."""
    from .protocol import summary
    key = runner._prepare({k: tuple(feeds[k].shape) for k in runner.inputs})
    for k in runner.inputs:
        runner._in[k].copy_(feeds[k])
    for _ in range(warmup):
        runner.execute(key)
    torch.cuda.synchronize()
    stream = torch.cuda.current_stream()
    ts = []
    for _ in range(n):
        if buffer_s > 0:
            time.sleep(buffer_s)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(stream)
        runner.execute(key)
        b.record(stream)
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1000.0)
    out = summary(ts)
    out.update({"min_ms": 1000 * min(ts), "buffer_s": buffer_s, "cuda_graph": runner.use_graph, "warmup": warmup})
    return out


# ------------------------------------------------------------------------------------------------------- trtexec
TRTEXEC = {"workspace_mb": 4096, "warmup_ms": 500, "duration_s": 10, "avg_runs": 1000, "device": 0}


def trtexec_commands(onnx, engine, times_json=None, fp16: bool = True, trtexec: str = "trtexec",
                     workspace_mb: int = TRTEXEC["workspace_mb"], warmup_ms: int = TRTEXEC["warmup_ms"],
                     duration_s: int = TRTEXEC["duration_s"], avg_runs: int = TRTEXEC["avg_runs"],
                     device: int | None = TRTEXEC["device"]) -> tuple[list[str], list[str]]:
    """The paper's two trtexec command lines: the build (FP16 by default) and the benchmark of the engine.

        trtexec --onnx=X.onnx --saveEngine=X.engine --memPoolSize=workspace:4096 --skipInference --device=0 --fp16
        trtexec --loadEngine=X.engine --warmUp=500 --duration=10 --avgRuns=1000 --device=0 --useCudaGraph \\
                --useSpinWait --exportTimes=times.json
    """
    build = [trtexec, f"--onnx={onnx}", f"--saveEngine={engine}", f"--memPoolSize=workspace:{workspace_mb}",
             "--skipInference"]
    bench = [trtexec, f"--loadEngine={engine}", f"--warmUp={warmup_ms}", f"--duration={duration_s}",
             f"--avgRuns={avg_runs}"]
    if device is not None:
        build.append(f"--device={device}")
        bench.append(f"--device={device}")
    if fp16:
        build.append("--fp16")
    bench += ["--useCudaGraph", "--useSpinWait"]
    if times_json:
        bench.append(f"--exportTimes={times_json}")
    return build, bench


def parse_trtexec(text: str) -> dict:
    """The summary statistics trtexec prints (ms): GPU Compute Time, Latency, Enqueue Time, H2D / D2H Latency."""
    stats: dict = {}
    for prefix, key in (("GPU Compute Time", "gpu_compute"), ("Latency", "latency"), ("Enqueue Time", "enqueue"),
                        ("H2D Latency", "h2d"), ("D2H Latency", "d2h")):
        m = re.search(rf"(?:^|\]\s){re.escape(prefix)}:\s*([^\n]+)", text, re.MULTILINE)   # not "H2D Latency"
        if not m:
            continue
        line = m.group(1)
        for label in ("min", "max", "mean", "median"):
            v = re.search(rf"{label}\s*=\s*([0-9.]+)\s*ms", line, flags=re.IGNORECASE)
            if v:
                stats[f"{key}_{label}_ms"] = float(v.group(1))
        for p in (90, 95, 99):
            v = re.search(rf"percentile\({p}%\)\s*=\s*([0-9.]+)\s*ms", line)
            if v:
                stats[f"{key}_p{p}_ms"] = float(v.group(1))
    m = re.search(r"Throughput:\s*([0-9.]+)\s*qps", text)
    if m:
        stats["throughput_qps"] = float(m.group(1))
    return stats


def trtexec_accepts_fp16(trtexec: str) -> bool:
    """True when trtexec accepts --fp16 (TensorRT 10). TensorRT 11 builds strongly typed networks and rejects it."""
    try:
        p = subprocess.run([trtexec, "--help"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return re.search(r"^\s*--fp16\b", (p.stdout or "") + (p.stderr or ""), re.MULTILINE) is not None


def run_trtexec(onnx, workdir, fp16: bool = True, trtexec: str | None = None, device: int | None = 0,
                rebuild: bool = False, timeout_s: int = 3600) -> dict:
    """Build the engine with trtexec (unless it exists) and benchmark it with the paper's flags. Returns the commands,
    the parsed statistics (``gpu_compute_median_ms`` is the paper's number) and the version line; logs in workdir."""
    exe = trtexec or os.environ.get("TRTEXEC") or shutil.which("trtexec")
    if not exe:
        raise MissingDependency("trtexec was not found (set TRTEXEC or add it to PATH); it ships with TensorRT's tar / "
                                "deb packages (e.g. libnvinfer-bin 10.16.1.11), not with the Python wheels")
    if fp16 and not trtexec_accepts_fp16(exe):
        raise MissingDependency(f"{exe} does not accept --fp16 (TensorRT >= 11); use the TensorRT 10 trtexec")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    stem = Path(onnx).stem + (".fp16" if fp16 else ".fp32")
    engine, times = workdir / f"{stem}.trtexec.engine", workdir / f"{stem}.times.json"
    build, bench = trtexec_commands(onnx, engine, times, fp16=fp16, trtexec=exe, device=device)
    out = {"build_command": build, "benchmark_command": bench, "engine": str(engine)}
    if rebuild or not engine.exists():
        p = subprocess.run(build, capture_output=True, text=True, timeout=timeout_s)
        (workdir / f"{stem}.build.log").write_text(p.stdout + "\n" + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"trtexec build failed (exit {p.returncode}); see {workdir / (stem + '.build.log')}")
    p = subprocess.run(bench, capture_output=True, text=True, timeout=timeout_s)
    text = p.stdout + "\n" + p.stderr
    (workdir / f"{stem}.benchmark.log").write_text(text)
    if p.returncode != 0:
        raise RuntimeError(f"trtexec benchmark failed (exit {p.returncode}); see {workdir / (stem + '.benchmark.log')}")
    out["stats"] = parse_trtexec(text)
    ver = re.search(r"TensorRT version:\s*([0-9.]+)", text) or re.search(r"\[TensorRT v(\d+)\]", text)
    out["tensorrt"] = ver.group(1) if ver else None
    if times.exists():
        try:
            rows = json.loads(times.read_text())
            gpu = [float(r["computeMs"]) for r in rows if "computeMs" in r]
            if gpu:
                out["trace"] = {"runs": len(gpu), "median_ms": float(np.median(gpu)),
                                "p90_ms": float(np.quantile(gpu, 0.9))}
        except (ValueError, KeyError, TypeError):
            pass
    return out
