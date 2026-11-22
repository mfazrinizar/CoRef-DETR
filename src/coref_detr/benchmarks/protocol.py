# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The shared latency protocol of the paper (Table 6, Fig. 1) and its instruments.

Every method is timed the same way, on one GPU, batch 1:

    images      a COCO split's images in the order of its annotation file; each file is read once before timing, so
                that no pass times the file system
    warm-up     the first 10 images, untimed
    timed       the next 200 images, back to back (the reported pass); optionally again with a 0.2 s idle buffer before
                each image, and once more with synchronised stage marks (the profile)
    per image   decode: the shared JPEG reader (PIL, RGB uint8 array), timed apart; method: from the upload of the
                decoded image to the final masks (COCO run-length), scores and categories in host memory; total =
                decode + method. The device is synchronised before and after each image; times are perf_counter's.
    statistics  median, mean and 90th percentile in ms (numpy; the percentile interpolates linearly)
    clocks      unlocked for Table 6 (the T4 hosts refused clock locks); SM / memory clocks, throttle
                reasons and temperature are polled with NVML during every pass, and a ResNet-50 anchor (random
                weights, FP32 eager, batch 1, 224 px, 30 warm-up + 200 timed forwards) is timed once per session, so
                that sessions can be compared. ``ClockLock`` locks the clocks where the host allows it.
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

WARMUP, TIMED, BUFFER_S = 10, 200, 0.2
PASSES = ("back_to_back", "buffered", "profiled")


def read_rgb(path) -> np.ndarray:
    """The shared image reader: PIL decode to an RGB uint8 [H, W, 3] array (the decode every method's timing
    excludes). RGB files only; other modes raise ValueError."""
    from PIL import Image
    im = Image.open(path)
    im.load()
    if im.mode != "RGB":
        raise ValueError(f"read_rgb: {path} is {im.mode}, not RGB")
    return np.asarray(im)


def summary(seconds: Sequence[float]) -> dict:
    """Median, mean and 90th percentile of per-image times (seconds in, ms out)."""
    v = np.asarray(list(seconds), dtype=np.float64)
    if v.size == 0:
        return {"median_ms": None, "mean_ms": None, "p90_ms": None, "n": 0}
    return {"median_ms": 1000 * float(np.median(v)), "mean_ms": 1000 * float(np.mean(v)),
            "p90_ms": 1000 * float(np.quantile(v, 0.9)), "n": int(v.size)}


def synchronizer(device=None) -> Callable[[], None]:
    """A function that waits for the device's queued work (a no-op on the CPU)."""
    import torch
    dev = torch.device(device) if device is not None else (torch.device("cuda") if torch.cuda.is_available() else None)
    if dev is not None and dev.type == "cuda":
        return lambda: torch.cuda.synchronize(dev)
    return lambda: None


class Clock:
    """Stage marks inside one image. Unprofiled (the reported passes) a mark only reads the clock; profiled, it waits
    for the device first, so each stage gets the GPU time it caused (sum of stages >= the unprofiled total)."""

    def __init__(self, profile: bool = False, synchronize: Callable[[], None] | None = None):
        self.profile, self.t = profile, {}
        self._sync = synchronize or (lambda: None)

    def mark(self, key: str, t0: float) -> float:
        """Accumulate the time since t0 under key (when profiling) and return the new time origin."""
        if self.profile:
            self._sync()
        t1 = time.perf_counter()
        if self.profile:
            self.t[key] = self.t.get(key, 0.0) + (t1 - t0)
        return t1


class _PciInfo(ctypes.Structure):       # nvmlPciInfo_t (v3)
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


_DEVICES: dict = {}                     # NVML index -> identity, read once per process (outside every timed window)


def _pci_key(text):
    """'00000000:00:04.0' / '0000:00:04.0' -> (domain, bus, device); None if unparsable."""
    try:
        dom, bus, rest = str(text).strip().split(":")
        return int(dom, 16), int(bus, 16), int(rest.split(".")[0], 16)
    except (ValueError, AttributeError):
        return None


def _nvml_device_info(nvml, dev, index: int) -> dict:
    """The monitored board: name, device count, PCI bus id and enforced power limit (W)."""
    if index in _DEVICES:
        return _DEVICES[index]
    info: dict = {"index": int(index)}
    with contextlib.suppress(AttributeError, OSError):
        buf = ctypes.create_string_buffer(96)
        if nvml.nvmlDeviceGetName(dev, buf, ctypes.c_uint(96)) == 0:
            info["name"] = buf.value.decode(errors="replace")
    with contextlib.suppress(AttributeError, OSError):
        n = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(n)) == 0:
            info["count"] = int(n.value)
    with contextlib.suppress(AttributeError, OSError):
        pci = _PciInfo()
        if nvml.nvmlDeviceGetPciInfo_v3(dev, ctypes.byref(pci)) == 0:
            info["pci_bus_id"] = pci.busId.decode(errors="replace")
    with contextlib.suppress(AttributeError, OSError):
        lim = ctypes.c_uint()
        if nvml.nvmlDeviceGetEnforcedPowerLimit(dev, ctypes.byref(lim)) == 0:
            info["power_limit_w"] = lim.value / 1000.0
    info["cuda_device_order"] = os.environ.get("CUDA_DEVICE_ORDER")
    info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    _DEVICES[index] = info
    return info


def _cuda0_pci_bus_id():
    """CUDA device 0's PCI bus id through the driver API, only when torch has already initialised CUDA in this
    process (never creates a GPU context itself)."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            cu = ctypes.CDLL("libcuda.so.1")
            d, buf = ctypes.c_int(), ctypes.create_string_buffer(64)
            if cu.cuInit(0) == 0 and cu.cuDeviceGet(ctypes.byref(d), 0) == 0 and \
                    cu.cuDeviceGetPCIBusId(buf, ctypes.c_int(64), d) == 0:
                return buf.value.decode(errors="replace")
    except Exception:                    # noqa: BLE001  (no driver or no torch: no check)
        return None
    return None


def _trapz_energy(power, t0, t1):
    """Joules from (perf_counter s, mW) samples over [t0, t1], the ends held at the first / last sample."""
    if not power or t0 is None or t1 is None or t1 <= t0:
        return None
    pts = [(t0, power[0][1])] + [p for p in power if t0 <= p[0] <= t1] + [(t1, power[-1][1])]
    return sum(0.5 * (pa + pb) * (tb - ta) for (ta, pa), (tb, pb) in zip(pts, pts[1:])) / 1000.0


class ThrottleMonitor:
    """NVML poller (context manager): SM and memory clocks, the throttle-reason mask, the temperature and the board
    power every ``every`` seconds. Reasons other than idle and the application-clock setting count as throttling.

    It also measures the board energy over its window (Supplementary Table S22): NVML's total-energy counter
    (nvmlDeviceGetTotalEnergyConsumption, mJ) is read on entry and on exit, so ``energy_j`` is the energy drawn while the
    timed loop runs, and ``energy_j / n`` is the energy per image. The power samples give a trapezoidal cross-check
    (``energy_trapz_j``) and the fallback where the counter is not supported. ``nvml_device`` names the monitored board
    and checks that it is CUDA device 0 (set CUDA_DEVICE_ORDER=PCI_BUS_ID, as coref-detr-benchmark does, so that CUDA
    and NVML count devices in the same order)."""
    REASONS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal", 0x40: "hw_thermal",
               0x80: "hw_power_brake"}

    def __init__(self, index: int = 0, every: float = 0.05):
        self.every, self.samples, self.ok, self.index = every, [], False, int(index)
        self.power, self.device = [], {}
        self._energy, self._energy_rc, self._window = [None, None], [None, None], [None, None]
        try:
            self.nvml, self.dev, self.ok = self._open(self.index)
        except (OSError, AttributeError):
            self.ok = False
        if self.ok:
            self.device = _nvml_device_info(self.nvml, self.dev, self.index)

    @staticmethod
    def _open(index: int):
        nvml = ctypes.CDLL(ctypes.util.find_library("nvidia-ml") or "libnvidia-ml.so.1")
        nvml.nvmlInit_v2()
        dev = ctypes.c_void_p()
        return nvml, dev, nvml.nvmlDeviceGetHandleByIndex_v2(int(index), ctypes.byref(dev)) == 0

    def _read_energy(self):
        """(mJ since the driver loaded, NVML return code); (None, None) when the symbol is missing."""
        e = ctypes.c_ulonglong()
        try:
            rc = int(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.dev, ctypes.byref(e)))
        except (AttributeError, OSError):
            return None, None
        return (int(e.value) if rc == 0 else None), rc

    def _poll(self):
        r, sm, mem, temp, pw = ctypes.c_ulonglong(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        while not self._stop.is_set():
            self.nvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.dev, ctypes.byref(r))
            self.nvml.nvmlDeviceGetClockInfo(self.dev, 0, ctypes.byref(sm))
            self.nvml.nvmlDeviceGetClockInfo(self.dev, 2, ctypes.byref(mem))
            self.nvml.nvmlDeviceGetTemperature(self.dev, 0, ctypes.byref(temp))
            with contextlib.suppress(AttributeError, OSError):
                if self.nvml.nvmlDeviceGetPowerUsage(self.dev, ctypes.byref(pw)) == 0:
                    self.power.append((time.perf_counter(), int(pw.value)))
            self.samples.append((int(r.value), int(sm.value), int(mem.value), int(temp.value)))
            time.sleep(self.every)

    def __enter__(self):
        if self.ok:
            self._energy[0], self._energy_rc[0] = self._read_energy()
        self._window[0] = time.perf_counter()
        if self.ok:
            self._stop = threading.Event()
            self._t = threading.Thread(target=self._poll, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._window[1] = time.perf_counter()
        if self.ok:
            self._energy[1], self._energy_rc[1] = self._read_energy()
            self._stop.set()
            self._t.join()

    def energy_summary(self) -> dict:
        """Board energy over the window: the counter difference (``energy_j``) where NVML supports it, else the
        trapezoid of the power samples; ``energy_used_j`` is the value to use, ``energy_source`` says which."""
        t0, t1 = self._window
        win = (t1 - t0) if t0 is not None and t1 is not None else None
        e0, e1 = self._energy
        ok = e0 is not None and e1 is not None and self._energy_rc == [0, 0] and e1 > e0 and bool(win and win > 0)
        ej = (e1 - e0) / 1000.0 if ok else None
        pw = [p[1] / 1000.0 for p in self.power]
        tz = _trapz_energy(self.power, t0, t1)
        dev = dict(self.device)
        if dev:
            c0 = _cuda0_pci_bus_id()
            a, b = _pci_key(c0), _pci_key(dev.get("pci_bus_id"))
            dev.update(cuda_device0_pci_bus_id=c0, same_board_as_cuda0=(a == b) if a and b else None)
        return {"energy_api_ok": ok, "energy_j": ej, "window_s": win, "mean_power_w": (ej / win) if ok else None,
                "power_samples": len(pw), "power_w_median": float(np.median(pw)) if pw else None,
                "power_w_max": max(pw) if pw else None, "energy_trapz_j": tz,
                "mean_power_trapz_w": (tz / win) if tz is not None and win else None,
                "energy_counter_over_trapz": (ej / tz) if ok and tz else None,
                "energy_source": "nvml_total_energy" if ok else ("power_trapz" if tz is not None else None),
                "energy_used_j": ej if ok else tz, "energy_nvml_rc": list(self._energy_rc), "nvml_device": dev}

    def summary(self) -> dict:
        if not self.ok:
            return {"available": False}
        if not self.samples:
            return {"available": True, **self.energy_summary()}
        seen = sorted({name for m, _, _, _ in self.samples for bit, name in self.REASONS.items() if m & bit})
        sm = [s[1] for s in self.samples]
        return {"available": True, "samples": len(self.samples), "throttled": bool(seen), "reasons": seen,
                "sm_clock_mhz": {"min": min(sm), "median": float(np.median(sm)), "max": max(sm)},
                "mem_clock_mhz_median": float(np.median([s[2] for s in self.samples])),
                "temp_c": {"min": min(s[3] for s in self.samples), "max": max(s[3] for s in self.samples)},
                **self.energy_summary()}


class _NoMonitor:
    def summary(self) -> dict:
        return {"available": False}


class ClockLock:
    """Lock the GPU's SM and memory clocks to their maximum with nvidia-smi for the duration of the block (persistence
    mode, --lock-gpu-clocks, --lock-memory-clocks; reset on exit). Needs root; where the host refuses, nothing changes
    and the refusal is recorded in ``log``. The T4 hosts of Table 6 refused, so its numbers are on unlocked clocks."""

    def __init__(self, index: int = 0, enabled: bool = True):
        self.index, self.enabled, self.log = str(index), enabled, {}

    def _smi(self, *args):
        try:
            p = subprocess.run(["nvidia-smi", "-i", self.index, *args], capture_output=True, text=True, timeout=60)
            return p.returncode, (p.stdout + p.stderr).strip()[:300]
        except (OSError, subprocess.TimeoutExpired) as e:
            return -1, str(e)

    def __enter__(self):
        if not self.enabled:
            return self
        rc, out = self._smi("--query-gpu=clocks.max.graphics,clocks.max.memory", "--format=csv,noheader,nounits")
        if rc != 0:
            self.log["error"] = out
            return self
        g, m = (int(v.strip()) for v in out.splitlines()[0].split(","))
        self.log["max_clocks_mhz"] = [g, m]
        self.log["persistence"] = self._smi("-pm", "1")
        self.log["lock_gpu"] = self._smi(f"--lock-gpu-clocks={g},{g}")
        self.log["lock_mem"] = self._smi(f"--lock-memory-clocks={m},{m}")
        self.log["locked"] = self.log["lock_gpu"][0] == 0 and self.log["lock_mem"][0] == 0
        return self

    def __exit__(self, *exc):
        if self.enabled and "max_clocks_mhz" in self.log:
            self.log["reset_gpu"] = self._smi("--reset-gpu-clocks")
            self.log["reset_mem"] = self._smi("--reset-memory-clocks")


def resnet50_anchor(device="cuda", n: int = 200, warmup: int = 30) -> dict:
    """The session anchor: torchvision ResNet-50 (random weights), FP32 eager, batch 1, 224 px, cuDNN autotuning off;
    statistics of n synchronised forwards after ``warmup``."""
    import torch
    import torchvision
    sync = synchronizer(device)
    prev = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        m = torchvision.models.resnet50(weights=None).to(device).eval()
        g = torch.Generator(device=device).manual_seed(336)
        x = torch.randn(1, 3, 224, 224, device=device, generator=g)
        ts = []
        with torch.no_grad():
            for i in range(warmup + n):
                sync()
                t0 = time.perf_counter()
                m(x)
                sync()
                if i >= warmup:
                    ts.append(time.perf_counter() - t0)
        del m
    finally:
        torch.backends.cudnn.benchmark = prev
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return summary(ts)


def _smi_query(fields: list[str]) -> list[dict]:
    """One dict per GPU from nvidia-smi --query-gpu ([] when nvidia-smi is unavailable)."""
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if p.returncode != 0 or not p.stdout.strip():
        return []
    return [dict(zip(fields, (v.strip() for v in ln.split(",")))) for ln in p.stdout.strip().splitlines()]


def environment(device=None) -> dict:
    """The software and hardware a measurement ran on: GPU, driver, CUDA, cuDNN, TensorRT, PyTorch, Triton, Python,
    CPU, power limit and clock ceilings (nvidia-smi), and the relevant environment variables."""
    import torch
    import torchvision
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu": platform.processor() or None,
           "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
           "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
           "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS") if os.environ.get(k)}}
    try:
        import triton
        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    from .engines import tensorrt_version
    env["tensorrt"] = tensorrt_version()
    try:
        import onnx
        env["onnx"] = onnx.__version__
    except ImportError:
        env["onnx"] = None
    if torch.cuda.is_available():
        dev = torch.device(device) if device is not None else torch.device("cuda")
        idx = dev.index if dev.type == "cuda" and dev.index is not None else torch.cuda.current_device()
        env["gpu"] = torch.cuda.get_device_name(idx)
        env["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(idx)))
        env["gpu_memory_mib"] = torch.cuda.get_device_properties(idx).total_memory // 2**20
    try:
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    env["cpu"] = ln.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    env["nvidia_smi"] = _smi_query(["name", "driver_version", "power.limit", "clocks.max.graphics",
                                    "clocks.max.memory", "temperature.gpu", "persistence_mode"]) or None
    return env


# ------------------------------------------------------------------------------------------------ the timing loop
def prewarm(paths: Sequence) -> int:
    """Read each file once (page cache), so that no timed image measures the file system."""
    for p in paths:
        Path(p).read_bytes()
    return len(paths)


def time_images(step: Callable, paths: Sequence, *, warmup: int = WARMUP, n: int = TIMED, buffer_s: float = BUFFER_S,
                passes: Sequence[str] = ("back_to_back",), synchronize: Callable[[], None] | None = None,
                device_index: int = 0, monitor: bool = True, log: Callable | None = print) -> dict:
    """The protocol's timing loop.

    ``step(path, clock)`` processes one image and must return with its final outputs in host memory, as a dict with
    "decode_s" (the shared reader's time inside the step) and optional per-image numbers (counts) to average. The
    first ``warmup`` paths are run untimed; the next ``n`` are timed in each pass of ``passes``: "back_to_back" (the
    paper's pass), "buffered" (``buffer_s`` of idle GPU before each image) and "profiled" (buffered, with synchronised
    stage marks). ``device_index`` is the NVML index of the GPU to monitor (``monitor=False``: no NVML). Returns per
    pass: total, decode and method statistics, the NVML summary, per-image means, and the stage statistics of the
    profiled pass."""
    sync = synchronize or synchronizer()
    paths = list(paths)
    if len(paths) < warmup + 1:
        raise ValueError(f"need more than {warmup} images, got {len(paths)}")
    timed = paths[warmup:warmup + n]
    out = {"warmup": warmup, "n": len(timed), "buffer_s": buffer_s, "images": [Path(p).name for p in timed],
           "files_prewarmed": prewarm(paths[:warmup + n]), "passes": {}}
    for p in paths[:warmup]:
        step(p, Clock(False, sync))
    sync()
    for mode in passes:
        if mode not in PASSES:
            raise ValueError(f"unknown pass {mode!r}; expected one of {PASSES}")
        rows = []
        with (ThrottleMonitor(device_index) if monitor else contextlib.nullcontext(_NoMonitor())) as th:
            for p in timed:
                if mode != "back_to_back" and buffer_s > 0:
                    time.sleep(buffer_s)
                clock = Clock(mode == "profiled", sync)
                sync()
                t1 = time.perf_counter()
                r = step(p, clock)
                sync()
                t2 = time.perf_counter()
                row = {k: float(v) for k, v in r.items() if isinstance(v, (int, float)) and k != "decode_s"}
                row.update(total=t2 - t1, decode=float(r["decode_s"]), method=t2 - t1 - float(r["decode_s"]))
                rows.append((row, dict(clock.t)))
        res = {k: summary([r[k] for r, _ in rows]) for k in ("total", "decode", "method")}
        extra = sorted({k for r, _ in rows for k in r} - {"total", "decode", "method"})
        res["per_image_mean"] = {k: float(np.mean([r.get(k, 0.0) for r, _ in rows])) for k in extra}
        res["throttle"] = th.summary()
        if res["throttle"].get("energy_used_j") is not None:          # Supplementary Table S22: J per timed image
            res["energy_j_per_image"] = res["throttle"]["energy_used_j"] / len(rows)
        if mode == "profiled":
            keys = sorted({k for _, s in rows for k in s})
            res["stages"] = {k: summary([s.get(k, 0.0) for _, s in rows]) for k in keys}
        out["passes"][mode] = res
        if log:
            m, tt = res["method"], res["total"]
            log(f"{mode}: method {m['median_ms']:.1f} / {m['mean_ms']:.1f} / {m['p90_ms']:.1f} ms, total "
                f"{tt['median_ms']:.1f} / {tt['mean_ms']:.1f} / {tt['p90_ms']:.1f} ms (median / mean / p90, "
                f"{len(rows)} images)" + (f"; {res['energy_j_per_image']:.2f} J/image at "
                                          f"{res['throttle']['energy_used_j'] / res['throttle']['window_s']:.1f} W"
                                          if "energy_j_per_image" in res else ""))
    return out


def split_images(split, limit: int | None = None) -> list[Path]:
    """The image paths of a COCO split folder (images + _annotations.coco.json), in the annotation file's order."""
    split = Path(split)
    ann = json.loads((split / "_annotations.coco.json").read_text())
    ims = ann["images"][:limit] if limit else ann["images"]
    return [split / im["file_name"] for im in ims]
