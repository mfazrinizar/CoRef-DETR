# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""coref-detr-benchmark: latency measurement as in the paper (docs/benchmark.md).

The paper's latency protocol (Table 6, Fig. 1): one GPU (NVIDIA T4), batch 1, the images of a test split in
annotation order; each file read once before timing; 10 warm-up images, then 200 images timed back to back; per image,
the JPEG decode (PIL, shared by all methods) is timed apart and "method" runs from the upload of the decoded image to
the final masks (COCO run-length), scores and categories in host memory; median, mean and 90th percentile; GPU clocks
unlocked but monitored (NVML), and a ResNet-50 anchor per session.

subcommands:
  e2e        end-to-end latency of CoRef-DETR / CoRef-DETR-HR (TensorRT pipeline; Table 6 rows)
  trtexec    engine-only latency of a detector with the paper's trtexec commands (Supplementary Table S1)
  engine     engine-only latency of any TensorRT engine with CUDA events (single-artifact style)
  export     ONNX files of the pipeline engines, the single artifact, the refiner and the crop encoder
  build      a TensorRT engine from an ONNX file with the paper's builder settings
  fit-probe  a CPC probe on another crop encoder (DINOv2-S, for the fastest operating point)
  env        the hardware and software of this machine (what every result records)
  anchor     the ResNet-50 session anchor
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

FILES = {  # system -> (detector, refiner) in --weights-dir (the released layout)
    "coref": ("CoRef-DETR/coref-detr_{p}_detector.pth", "CoRef-DETR/coref-detr_{p}_pbr.pth"),
    "coref_hr": ("CoRef-DETR-HR/coref-detr-hr_{p}_detector.pth", "CoRef-DETR-HR/coref-detr-hr_{p}_pbr.pth"),
    "baseline": ("Baseline/baseline_{p}_s{seed}.pth", None),
}
PROBES = {"dinov2-b": "CPC/cpc_{p}_probe.npz", "dinov2-s": "CPC/cpc_{p}_probe_dinov2-s.npz"}


class _Help(argparse.ArgumentDefaultsHelpFormatter):
    """Shows a default only where it says something (not None / False, and not already in the help text)."""

    def _get_help_string(self, action):
        text = action.help or ""
        if action.default in (None, False, argparse.SUPPRESS) or "default" in text:
            return text
        return f"{text} (default: %(default)s)" if text else "default: %(default)s"


def _device(a) -> str:
    import torch
    return a.device or ("cuda" if torch.cuda.is_available() else "cpu")


def _files(a, need_refiner: bool = True) -> tuple[str, str | None]:
    det, ref = a.detector, getattr(a, "refiner", None)
    if a.system:
        if not a.protocol:
            raise SystemExit("--system needs --protocol")
        d, r = FILES[a.system]
        det = det or str(Path(a.weights_dir) / d.format(p=a.protocol, seed=getattr(a, "seed", 17)))
        ref = ref or (str(Path(a.weights_dir) / r.format(p=a.protocol)) if r else None)
    if not det:
        raise SystemExit("give --system and --protocol, or --detector")
    if need_refiner and not ref:
        raise SystemExit("the pipeline needs a boundary refiner (--refiner, or --system coref / coref_hr)")
    return det, ref


def _write(path, obj) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(obj, indent=1, default=str) + "\n")
        print(f"-> {path}")


def _common(p: argparse.ArgumentParser, refiner: bool = True) -> None:
    p.add_argument("--system", choices=sorted(FILES), help="pick the released files of a protocol by name")
    p.add_argument("--protocol", help="uiis, uiis10k, usis10k, usis10k_multi or usis16k")
    p.add_argument("--weights-dir", default="weights", help="folder of the released weights")
    p.add_argument("--detector", help="a detector checkpoint (instead of --system)")
    if refiner:
        p.add_argument("--refiner", help="a boundary-refiner checkpoint (instead of --system)")
    p.add_argument("--seed", type=int, default=17, help="baseline seed (17, 29, 43)")
    p.add_argument("--device", help="default: cuda if available")


# ------------------------------------------------------------------------------------------------------- e2e
def cmd_e2e(a) -> int:
    from . import protocol as P
    from .pipeline import RealTimePipeline
    det, ref = _files(a)
    probe = a.probe
    if a.cpc and not probe:
        if not a.protocol:
            raise SystemExit("--cpc needs --probe or --protocol")
        probe = str(Path(a.weights_dir) / PROBES[a.encoder].format(p=a.protocol))
    if a.split:
        paths = P.split_images(a.split, a.warmup + a.n)
    elif a.images:
        paths = [Path(p) for p in a.images]
    else:
        raise SystemExit("give --split (a COCO split folder) or --images")
    dev = _device(a)
    pipe = RealTimePipeline(det, ref, probe if a.cpc else None, protocol=a.protocol, regime=a.regime,
                            encoder=a.encoder, encoder_weights=a.encoder_weights, weights_dir=a.weights_dir,
                            device=dev, backend=a.backend, precision=a.precision, pbr=a.pbr, kernels=a.kernels,
                            workdir=a.workdir, rebuild=a.rebuild)
    res = {"pipeline": pipe.info, "builds": pipe.builds, "environment": P.environment(dev),
           "list": str(a.split) if a.split else None}
    if a.verify:
        vpaths = P.split_images(a.verify_split, a.verify) if a.verify_split else paths[:a.verify]
        res["verify"] = pipe.verify(vpaths)
        print("verify:", json.dumps(res["verify"]), flush=True)
    passes = [s for s in a.passes.split(",") if s]
    with P.ClockLock(enabled=a.lock_clocks) as lock:
        res["latency"] = P.time_images(pipe.step, paths, warmup=a.warmup, n=a.n, buffer_s=a.buffer, passes=passes,
                                       synchronize=P.synchronizer(dev))
    res["clock_lock"] = lock.log if a.lock_clocks else {"requested": False}
    if pipe.hash_fallbacks:
        res["hash_fallbacks"] = pipe.hash_fallbacks
    if a.anchor:
        res["anchor_resnet50_fp32"] = P.resnet50_anchor(dev)
        print(f"anchor (ResNet-50, FP32): {res['anchor_resnet50_fp32']['median_ms']:.2f} ms median", flush=True)
    if a.predictions:
        if not a.split:
            raise SystemExit("--predictions needs --split")
        recs = pipe.predict_split(a.split)
        _write(a.predictions, recs)
        if a.eval:
            from ..evaluation import evaluate
            area = "usis" if (a.protocol == "usis16k" or "usis16k" in str(a.split)) else "coco"
            res["ap"] = evaluate(Path(a.split) / "_annotations.coco.json", recs, area)
            print("AP:", json.dumps({k: round(v, 2) for k, v in res["ap"].items()}), flush=True)
    _write(a.out, res)
    return 0


# ------------------------------------------------------------------------------------------------------- engines
def cmd_trtexec(a) -> int:
    from .engines import run_trtexec, trtexec_commands
    from .export import export_single
    from ..inference.predictor import load_detector
    det, _ = _files(a, need_refiner=False)
    work = Path(a.workdir)
    onnx = work / f"{Path(det).stem}_single.onnx"
    if a.rebuild or not onnx.exists():
        model, _ = load_detector(det, _device(a), proposal_selection=True)
        print(json.dumps(export_single(model, onnx)), flush=True)
        del model
    fp16 = not a.fp32
    if a.print_only:
        stem = onnx.stem + (".fp16" if fp16 else ".fp32")
        for cmd in trtexec_commands(onnx, work / f"{stem}.trtexec.engine", work / f"{stem}.times.json", fp16=fp16,
                                    trtexec=a.trtexec or "trtexec"):
            print(" ".join(cmd))
        return 0
    out = run_trtexec(onnx, work, fp16=fp16, trtexec=a.trtexec, rebuild=a.rebuild)
    from .protocol import environment
    out["environment"] = environment(_device(a))
    s = out["stats"]
    print(f"GPU compute time: median {s.get('gpu_compute_median_ms')} ms, mean {s.get('gpu_compute_mean_ms')} ms, "
          f"p90 {s.get('gpu_compute_p90_ms')} ms ({'FP16' if fp16 else 'FP32'}; the paper's number is the median)")
    _write(a.out, out)
    return 0


def cmd_engine(a) -> int:
    from .engines import EngineRunner, random_feeds, time_engine
    from .protocol import environment
    runner = EngineRunner(a.engine, use_graph=not a.no_graph)
    feeds = random_feeds(runner, dynamic_batch=a.batch)
    out = {"engine": a.engine, "inputs": {k: list(v.shape) for k, v in feeds.items()},
           "latency": time_engine(runner, feeds, n=a.n, warmup=a.warmup, buffer_s=a.buffer),
           "environment": environment()}
    L = out["latency"]
    print(f"engine (CUDA events): median {L['median_ms']:.2f} / mean {L['mean_ms']:.2f} / p90 {L['p90_ms']:.2f} ms, "
          f"fastest {L['min_ms']:.2f} ms ({L['n']} runs, {a.buffer} s idle before each)")
    _write(a.out, out)
    return 0


def cmd_build(a) -> int:
    from .engines import build_engine
    profiles = {}
    for spec in a.profile or []:
        name, *shapes = spec.split(":")
        mn, op, mx = (tuple(int(v) for v in s.split("x")) for s in shapes)
        profiles[name] = (mn, op, mx)
    print(json.dumps(build_engine(a.onnx, a.engine, fp16=not a.fp32, profiles=profiles or None)))
    return 0


def cmd_export(a) -> int:
    import torch
    from . import export as E
    from ..inference.predictor import load_detector
    from ..post_training import cpc as CPC
    from ..post_training import pbr as PBR
    out = Path(a.out)
    what = {s for s in a.what.split(",") if s}
    dev = _device(a)
    done = {}
    det = None
    if what & {"pipeline", "single", "single_eager", "refiner"}:
        det, ref = _files(a, need_refiner="refiner" in what)
        model, _ = load_detector(det, dev, proposal_selection=True)
        name = Path(det).stem
        if "pipeline" in what:
            done["pipeline"] = E.export_detector(model, out, name)
        if "single" in what:
            done["single"] = E.export_single(model, out / f"{name}_single.onnx")
        if "single_eager" in what:
            done["single_eager"] = E.export_single(model, out / f"{name}_single_eager.onnx", eager=True)
        if "refiner" in what:
            done["refiner"] = str(E.export_refiner(PBR.load_refiner(ref, dev), out / f"{name}_refiner.onnx"))
    if "encoder" in what:
        from .pipeline import load_crop_encoder
        enc = load_crop_encoder(a.encoder, a.encoder_weights, a.weights_dir, dev)
        if torch.device(dev).type == "cuda":
            enc = enc.half()                                          # as the pipeline exports it
        done["encoder"] = str(E.export_encoder(enc, out / f"encoder_{a.encoder}_{CPC.CROP}x{CPC.TOPN}.onnx",
                                               batch=CPC.TOPN, crop=CPC.CROP))
    print(json.dumps(done, indent=1, default=str))
    return 0


# ------------------------------------------------------------------------------------------------------- others
def cmd_fit_probe(a) -> int:
    import numpy as np
    from ..post_training import cpc as CPC
    from .pipeline import load_crop_encoder
    dev = _device(a)
    enc = load_crop_encoder(a.encoder, a.encoder_weights, a.weights_dir, dev)
    X, y, img, C = CPC.gt_crop_features(Path(a.data) / "train", enc, dev)
    print(f"{len(X)} training crops, {C} categories, {X.shape[1]}-d features", flush=True)
    pr = CPC.fit_probe(X, y, img, C, device=dev)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **pr)
    print(f"probe (lambda {pr['lam']:g}) -> {a.out}")
    return 0


def cmd_env(a) -> int:
    from .protocol import environment
    print(json.dumps(environment(a.device), indent=1, default=str))
    return 0


def cmd_anchor(a) -> int:
    from .protocol import resnet50_anchor
    r = resnet50_anchor(_device(a), n=a.n, warmup=a.warmup)
    print(json.dumps(r))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="coref-detr-benchmark", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fmt = _Help

    p = sub.add_parser("e2e", formatter_class=fmt, help="end-to-end latency of CoRef-DETR / CoRef-DETR-HR",
                       description="End-to-end latency under the paper's protocol. Table 6: --system coref --cpc "
                                   "--precision fp32 | fp16 [--pbr budgeted [--encoder dinov2-s --probe P]]; "
                                   "--system coref_hr --cpc --precision fp32 | fp16; each list with its own model "
                                   "(uiis10k test list: --protocol uiis10k; usis16k: --protocol usis16k).")
    _common(p)
    p.add_argument("--probe", help="CPC probe (default with --cpc: the released one of --protocol)")
    p.add_argument("--cpc", action="store_true", help="add the crop-probe category branch")
    p.add_argument("--regime", choices=("gate", "soft"), help="CPC update (default: the paper's for --protocol)")
    p.add_argument("--encoder", choices=("dinov2-b", "dinov2-s"), default="dinov2-b", help="CPC crop encoder")
    p.add_argument("--encoder-weights", help="the encoder's safetensors (default: downloaded into --weights-dir)")
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                   help="detector engines: fp32 = the accuracy reported in the paper; refiner and crop encoder are "
                        "FP16 engines")
    p.add_argument("--pbr", choices=("full", "budgeted", "cheap"), default="full",
                   help="PBR selection: full (score >= 0.02, <= 64 patches per mask) or budgeted (>= 0.10, <= 32; 'cheap' is the same)")
    p.add_argument("--backend", choices=("tensorrt", "torch"), default="tensorrt",
                   help="TensorRT engines (the paper's) or the PyTorch networks")
    p.add_argument("--kernels", choices=("triton", "torch"),
                   help="post-detector path (default: triton on CUDA when installed, else the reference path)")
    p.add_argument("--workdir", default="benchmark_engines", help="ONNX files and engines (built once, cached)")
    p.add_argument("--rebuild", action="store_true", help="export and build again")
    p.add_argument("--split", help="a COCO split folder: its first warmup + n images, in annotation order")
    p.add_argument("--images", nargs="*", help="image files instead of --split")
    p.add_argument("--warmup", type=int, default=10, help="untimed warm-up images (the first of the list)")
    p.add_argument("--n", type=int, default=200, help="timed images (after the warm-up images)")
    p.add_argument("--buffer", type=float, default=0.2, help="idle seconds before each image (buffered passes)")
    p.add_argument("--passes", default="back_to_back",
                   help="comma-separated: back_to_back (the paper's), buffered, profiled (stage breakdown)")
    p.add_argument("--verify", type=int, default=0, help="first compare the GPU kernels with the reference path on "
                                                         "N images (masks, groups, Q, scores, CPC)")
    p.add_argument("--verify-split", help="split for --verify (default: the timed list)")
    p.add_argument("--anchor", action=argparse.BooleanOptionalAction, default=True, help="time the ResNet-50 anchor")
    p.add_argument("--lock-clocks", action="store_true", help="try to lock the GPU clocks (root; the T4 hosts of "
                                                              "Table 6 refused)")
    p.add_argument("--predictions", help="also write COCO results of the whole split with this pipeline")
    p.add_argument("--eval", action="store_true", help="score --predictions (mask AP)")
    p.add_argument("--out", help="result JSON")
    p.set_defaults(fn=cmd_e2e)

    p = sub.add_parser("trtexec", formatter_class=fmt, help="engine-only latency with the paper's trtexec commands",
                       description="Exports the single artifact (native top-k, last-layer boxes / logits / masks, "
                                   "fixed input) and runs trtexec: build with --fp16 and a 4 GiB workspace, then "
                                   "--warmUp=500 --duration=10 --avgRuns=1000 --useCudaGraph --useSpinWait. The "
                                   "paper reports the median GPU compute time (FP16; T4: 5.67 / 8.36 / 14.06 ms for "
                                   "baseline / coref / coref_hr).")
    _common(p, refiner=False)
    p.add_argument("--workdir", default="benchmark_trtexec")
    p.add_argument("--fp32", action="store_true", help="FP32 engine instead of FP16")
    p.add_argument("--trtexec", help="path of trtexec (default: $TRTEXEC or PATH)")
    p.add_argument("--print-only", action="store_true", help="export, then print the two commands")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--out", help="result JSON")
    p.set_defaults(fn=cmd_trtexec)

    p = sub.add_parser("engine", formatter_class=fmt, help="engine-only latency with CUDA events",
                       description="CUDA events around the engine execution only, one run at a time after an idle "
                                   "buffer, the engine replayed as a CUDA graph; random inputs of its shapes.")
    p.add_argument("--engine", required=True, help="a serialized TensorRT engine")
    p.add_argument("--n", type=int, default=200, help="timed runs")
    p.add_argument("--warmup", type=int, default=10, help="untimed runs first (incl. the CUDA-graph capture)")
    p.add_argument("--buffer", type=float, default=0.2, help="idle seconds before each run (0 = back to back)")
    p.add_argument("--no-graph", action="store_true", help="plain enqueue instead of CUDA-graph replay")
    p.add_argument("--batch", type=int, default=1024, help="size of a dynamic first dimension")
    p.add_argument("--out", help="result JSON")
    p.set_defaults(fn=cmd_engine)

    p = sub.add_parser("export", formatter_class=fmt, help="ONNX files (opset 17, fixed shapes)")
    _common(p)
    p.add_argument("--what", default="pipeline,refiner", help="comma-separated: pipeline (engines A and B), single "
                                                              "(trtexec's artifact), single_eager (the CUDA-event "
                                                              "columns' artifact), refiner, encoder")
    p.add_argument("--encoder", choices=("dinov2-b", "dinov2-s"), default="dinov2-b")
    p.add_argument("--encoder-weights")
    p.add_argument("--out", required=True, help="output folder")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("build", formatter_class=fmt, help="a TensorRT engine from an ONNX file")
    p.add_argument("--onnx", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--fp32", action="store_true", help="without FP16 (default: FP16 allowed)")
    p.add_argument("--profile", action="append", help="dynamic input: name:MINxDIMS:OPTxDIMS:MAXxDIMS, e.g. "
                                                      "x:1x5x32x32:1024x5x32x32:1024x5x32x32 (the refiner)")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("fit-probe", formatter_class=fmt, help="a CPC probe on DINOv2-S features",
                       description="The probe fit of post_training/cpc.py (ground-truth crops of the "
                                   "training split, standardised features, l2-penalised softmax regression with "
                                   "image-grouped 5-fold cross-validation) on another crop encoder.")
    p.add_argument("--data", required=True, help="benchmark folder with a train split")
    p.add_argument("--encoder", choices=("dinov2-b", "dinov2-s"), default="dinov2-s")
    p.add_argument("--encoder-weights")
    p.add_argument("--weights-dir", default="weights")
    p.add_argument("--out", required=True)
    p.add_argument("--device")
    p.set_defaults(fn=cmd_fit_probe)

    p = sub.add_parser("env", help="hardware and software of this machine")
    p.add_argument("--device")
    p.set_defaults(fn=cmd_env)

    p = sub.add_parser("anchor", formatter_class=fmt, help="the ResNet-50 session anchor")
    p.add_argument("--device")
    p.add_argument("--n", type=int, default=200, help="timed forwards")
    p.add_argument("--warmup", type=int, default=30, help="untimed forwards first")
    p.set_defaults(fn=cmd_anchor)
    return ap


def main(argv=None) -> int:
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "4")                                 # four CPU threads, set before torch loads
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")          # CUDA device 0 = NVML index 0 (energy, clocks)
    from .engines import MissingDependency
    a = parser().parse_args(argv)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    try:
        return a.fn(a)
    except (MissingDependency, ValueError, FileNotFoundError) as e:    # missing TensorRT / onnx / trtexec, bad settings
        print(f"coref-detr-benchmark: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
