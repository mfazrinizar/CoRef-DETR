# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CoRef-DETR / CoRef-DETR-HR end to end as the paper timed it: the real-time pipeline of Table 6 and Fig. 1.

Per image (batch 1):

    decode      the shared reader (PIL -> RGB uint8 array); timed apart from the method
    upload      the uint8 array to the GPU
    preprocess  / 255, resize to the model frame (antialiased bilinear), ImageNet normalisation
    detector    TensorRT engine A -> P (PyTorch) -> engine B, FP32 ("exact") or FP16; or the PyTorch detector.
                L: the class posteriors of the last two decoder layers, averaged
    select      the 50 highest query-category scores above 0.001; detections that share a query and a refinement
                decision share a mask, so each distinct (query, refined) mask is processed once
    masks       kernels.window_masks: windowed upsample, PBR for detections with score >= 0.02 (at most 64 patches per
                mask; the budgeted setting: >= 0.10, at most 32) through the refiner engine (FP16), Q, run-length output;
                or the reference path (post_training/pbr.py, quality.py on full-resolution logits)
    CPC         the three highest-scoring distinct masks: Pillow-exact crops on the GPU, the crop encoder (DINOv2-B or
                DINOv2-S, FP16 engine at batch 3), the probe, and the regime's update (post_training/cpc.py)
    host        masks as COCO run-length transitions, scores and categories end in host memory

The pipeline returns the same detections as ``coref_detr.inference.Predictor`` up to precision: the masks, Q and the
CPC update are computed exactly as there (Q's sums in another order); TensorRT engines change the network outputs by
their arithmetic (FP32 engines by rounding; FP16 by up to the AP differences of Table 6). See docs/benchmark.md.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data import IMAGENET_MEAN, IMAGENET_STD
from ..inference.predictor import BIG_PIXELS, MEM_BUDGET, NUM_SELECT, REGIMES, SCORE_THRESHOLD, load_detector
from ..models.dinov2 import Dinov2Encoder, dinov2_base, load_safetensors
from ..post_training import cpc as CPC
from ..post_training import pbr as PBR
from ..post_training import quality as Q
from ..post_training.layer_average import average_last_layers
from .export import RefinerCore, select_proposals
from .postprocess import (first_occurrence_ids, mask_transitions, rle_compressed, support_boxes, windows_host)
from .protocol import Clock, read_rgb

PBR_SETTINGS = {"full": (PBR.SCORE_MIN, PBR.MAX_PATCHES), "budgeted": (0.10, 32),  # (score threshold, patches per mask)
                "cheap": (0.10, 32)}                                               # "cheap": the same as "budgeted"
DINOV2_SMALL_URL = ("https://huggingface.co/facebook/dinov2-small/resolve/"
                    "ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors")
ENCODERS = ("dinov2-b", "dinov2-s")


def load_crop_encoder(name: str = "dinov2-b", weights=None, cache_dir="weights", device="cpu") -> Dinov2Encoder:
    """The frozen CPC crop encoder: DINOv2-B (the paper's system) or DINOv2-S (the fastest operating point; it needs a
    probe fitted on its features, see ``coref-detr-benchmark fit-probe``). Downloaded once into ``cache_dir``."""
    if name == "dinov2-b":
        return dinov2_base(weights, cache_dir=cache_dir, device=device)
    if name != "dinov2-s":
        raise ValueError(f"unknown crop encoder {name!r}; expected one of {ENCODERS}")
    path = Path(weights) if weights else Path(cache_dir) / "dinov2-small.safetensors"
    if not path.exists():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading DINOv2-S to {path}", flush=True)
        urllib.request.urlretrieve(DINOV2_SMALL_URL, path)
    model = Dinov2Encoder("small")
    model.load_state_dict(load_safetensors(path))
    return model.to(device).eval()


class TorchRefiner:
    """The refiner core in PyTorch with the engine interface: run(x=...) -> {"delta": head(body(x))}."""

    def __init__(self, net):
        self.core = RefinerCore(net).eval()

    def run(self, x):
        with torch.no_grad():
            return {"delta": self.core(x)}


class RefinerAsNet:
    """A refiner core (engine or PyTorch) as post_training/pbr.refine calls the network: (rgb, logit) -> logit + delta,
    with the input assembled as BoundaryRefiner.forward does."""

    def __init__(self, runner):
        self.runner = runner

    def __call__(self, rgb, logit):
        pi = logit.sigmoid()
        band = ((pi > 0.1) & (pi < 0.9)).float()
        x = torch.cat([rgb, (logit / 8).clamp(-2, 2), band], 1)
        return logit + self.runner.run(x=x.contiguous())["delta"].float()


class EncoderEngine:
    """The crop encoder engine at its fixed batch (fewer crops are zero-padded; each crop is computed independently),
    replayed as a CUDA graph: normalised crops [k, 3, 224, 224] -> [k, 2 d] float32."""

    def __init__(self, engine_path, crop: int = CPC.CROP):
        from .engines import EngineRunner
        self.run = EngineRunner(engine_path, use_graph=True)
        self.n = int(self.run.input_shape("pixels")[0])
        self.x = torch.zeros(self.n, 3, crop, crop, device="cuda", dtype=self.run.dtype("pixels"))

    def __call__(self, xb):
        k = int(xb.shape[0])
        self.x[:k].copy_(xb)
        if k < self.n:
            self.x[k:].zero_()
        return self.run(pixels=self.x)["feats"][:k].float()


@contextlib.contextmanager
def _patch_limit(max_patches: int):
    """post_training/pbr.refine with another per-mask patch limit (the budgeted setting), for the reference path."""
    held = PBR.MAX_PATCHES
    PBR.MAX_PATCHES = int(max_patches)
    try:
        yield
    finally:
        PBR.MAX_PATCHES = held


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RealTimePipeline:
    """The paper's real-time pipeline for one detector checkpoint.

    detector / refiner / probe: released files (the probe adds CPC; ``regime`` or ``protocol`` choose its update as
    the Predictor does). backend: "tensorrt" (engines built into ``workdir`` on first use) or "torch". precision: the
    detector engines' precision, "fp32" (the accuracy reported in the paper) or "fp16"; the refiner and crop-encoder
    engines are FP16.
    pbr: "full" or "budgeted" ("cheap" is the same). encoder: "dinov2-b" or "dinov2-s". kernels: "triton" (the paper's GPU kernels; default on
    CUDA when Triton is installed) or "torch" (the reference path; default otherwise)."""

    def __init__(self, detector, refiner, probe=None, *, protocol: str | None = None, regime: str | None = None,
                 encoder: str = "dinov2-b", encoder_weights=None, weights_dir="weights", device="cuda",
                 backend: str = "tensorrt", precision: str = "fp32", pbr: str = "full", kernels: str | None = None,
                 workdir="benchmark_engines", rebuild: bool = False, cudnn_benchmark: bool = True, log=print):
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        if backend not in ("tensorrt", "torch"):
            raise ValueError(f"backend must be 'tensorrt' or 'torch', got {backend!r}")
        if backend == "tensorrt" and not cuda:
            raise ValueError("the TensorRT backend needs a CUDA device")
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")
        if backend == "torch" and precision != "fp32":
            raise ValueError("the PyTorch backend runs the detector in FP32; FP16 is a TensorRT engine setting")
        if pbr not in PBR_SETTINGS:
            raise ValueError(f"pbr must be one of {sorted(PBR_SETTINGS)}, got {pbr!r}")
        if kernels is None:
            kernels = "triton" if cuda and importlib.util.find_spec("triton") is not None else "torch"
        self.kernels = kernels
        if self.kernels not in ("triton", "torch"):
            raise ValueError(f"kernels must be 'triton' or 'torch', got {self.kernels!r}")
        if self.kernels == "triton":
            from . import kernels as K                                 # needs Triton
            self.K = K
        self.backend, self.precision, self.pbr, self.log = backend, precision, pbr, log
        if cuda:
            torch.backends.cudnn.benchmark = cudnn_benchmark
        self.model, ck = load_detector(detector, self.device, proposal_selection=True)
        self.frame = int(self.model.frame)
        self.num_classes = int(ck["num_classes"])
        self.category_ids = [int(c["id"]) for c in ck["categories"]]
        self.net = PBR.load_refiner(refiner, self.device)
        self.score_min, self.max_patches = PBR_SETTINGS[pbr]
        self.probe = CPC.load_probe(probe) if probe else None
        self.regime = regime or REGIMES.get(protocol or ck.get("protocol"), "gate")
        self.cpc = self.probe is not None and bool(self.regime)
        self.encoder_name = encoder if self.cpc else None
        self.encoder = load_crop_encoder(encoder, encoder_weights, weights_dir, self.device) if self.cpc else None
        if self.cpc:
            d = 2 * int(self.encoder.layernorm.normalized_shape[0])
            if self.probe["W"].shape[0] != d:
                raise ValueError(f"the probe expects {self.probe['W'].shape[0]}-d features; {encoder} gives {d}-d")
        self.mean_std = (list(PBR.MEAN), list(PBR.STD))
        self.cmean = torch.tensor(CPC.MEAN, device=self.device).view(1, 3, 1, 1)
        self.cstd = torch.tensor(CPC.STD, device=self.device).view(1, 3, 1, 1)
        self.engA = self.engB = self.enc_engine = None
        self.refiner_core = TorchRefiner(self.net)
        self.builds, self.engine_files, self.info_files = {}, {}, (detector, refiner)
        if backend == "tensorrt":
            self._attach(Path(workdir), Path(detector).stem, rebuild)
        self.hash_fallbacks = 0
        self.info = {"detector": str(detector), "refiner": str(refiner), "probe": str(probe) if probe else None,
                     "arch": ck["arch"], "frame": self.frame, "num_classes": self.num_classes, "backend": backend,
                     "precision": precision, "pbr": {"setting": pbr, "score_min": self.score_min,
                                                     "max_patches": self.max_patches},
                     "cpc": self.cpc, "regime": self.regime if self.cpc else None, "encoder": self.encoder_name,
                     "kernels": self.kernels, "engines": self.engine_files, "params_m": self.param_counts()}

    # ----------------------------------------------------------------------------------------------- engines
    def _attach(self, workdir: Path, name: str, rebuild: bool) -> None:
        """Export and build (once, cached in workdir) the detector engines A / B, the refiner and the crop encoder."""
        from .engines import EngineRunner, build_engine, tensorrt_version
        from .export import export_detector, export_encoder, export_refiner
        workdir.mkdir(parents=True, exist_ok=True)
        gpu = torch.cuda.get_device_name(self.device)
        trt_version = tensorrt_version()

        def cached(onnx: Path, engine: Path, **kw) -> Path:
            meta = engine.with_suffix(".json")
            want = {"onnx_sha256": _sha(onnx), "gpu": gpu, "tensorrt": trt_version,
                    **{k: str(v) for k, v in kw.items()}}
            if rebuild or not engine.exists() or not meta.exists() or json.loads(meta.read_text()) != want:
                self.log(f"building {engine.name} (TensorRT {trt_version}, {gpu})")
                self.builds[engine.name] = build_engine(onnx, engine, **kw)
                meta.write_text(json.dumps(want, indent=1) + "\n")
            return engine

        fa, fb, fr = workdir / f"{name}_A.onnx", workdir / f"{name}_B.onnx", workdir / f"{name}_refiner.onnx"
        source = workdir / f"{name}_onnx.json"                        # the checkpoints the ONNX files come from
        want = {"detector_sha256": _sha(self.info_files[0]), "refiner_sha256": _sha(self.info_files[1])}
        stale = rebuild or not source.exists() or json.loads(source.read_text()) != want
        if stale or not (fa.exists() and fb.exists()):
            self.log(f"exporting {fa.name}, {fb.name}")
            export_detector(self.model, workdir, name)
        if stale or not fr.exists():
            export_refiner(self.net, fr)
        source.write_text(json.dumps(want, indent=1) + "\n")
        fp16 = self.precision == "fp16"
        tag = "fp16" if fp16 else "fp32"
        ea = cached(fa, workdir / f"{name}_A_{tag}.engine", fp16=fp16)
        eb = cached(fb, workdir / f"{name}_B_{tag}.engine", fp16=fp16)
        nb = PBR.NET_BATCH
        er = cached(fr, workdir / f"{name}_refiner_fp16.engine", fp16=True,
                    profiles={"x": ((1, 5, PBR.PATCH, PBR.PATCH), (nb, 5, PBR.PATCH, PBR.PATCH),
                                    (nb, 5, PBR.PATCH, PBR.PATCH))})
        self.engA, self.engB = EngineRunner(ea, use_graph=True), EngineRunner(eb, use_graph=True)
        self.refiner_core = EngineRunner(er, use_graph=False)
        self.engine_files = {"A": str(ea), "B": str(eb), "refiner": str(er)}
        if self.cpc:
            fe = workdir / f"encoder_{self.encoder_name}_{CPC.CROP}x{CPC.TOPN}.onnx"
            if rebuild or not fe.exists():
                self.encoder = self.encoder.half()                    # the crop encoder runs in FP16
                export_encoder(self.encoder, fe, batch=CPC.TOPN, crop=CPC.CROP)
            ee = cached(fe, fe.with_name(fe.stem + "_fp16.engine"), fp16=True)
            self.enc_engine = EncoderEngine(ee)
            self.engine_files["encoder"] = str(ee)

    def param_counts(self) -> dict:
        """Parameters (millions) of the networks the pipeline runs."""
        out = {"detector": sum(p.numel() for p in self.model.parameters()) / 1e6,
               "refiner": sum(p.numel() for p in self.net.parameters()) / 1e6}
        if self.encoder is not None:
            out["crop_encoder"] = sum(p.numel() for p in self.encoder.parameters()) / 1e6
        return out

    # ----------------------------------------------------------------------------------------------- one image
    def _detect(self, x):
        """([class logits of the last two decoder layers], last-layer mask logits), batch 1."""
        if self.engA is None:
            out = self.model(x)
            return [out["aux_outputs"][-1]["pred_logits"], out["pred_logits"]], out["pred_masks"]
        a = self.engA(image=x)
        idx = select_proposals(self.model, a["scores"].float(), a["memory"].float(), a["proposals"].float())
        b = self.engB(src=a["src"], pos=a["pos"], idx=idx.to(self.engB.dtype("idx")))
        return [b["logits3"], b["logits4"]], b["masks"]

    def __call__(self, path, clock: Clock | None = None, check: bool = False) -> dict:
        import torchvision.transforms.functional as TF
        clock = clock or Clock(False)
        t0 = t = time.perf_counter()
        a = read_rgb(path)                                            # the shared reader
        t_read = time.perf_counter()
        t = clock.mark("decode", t)
        u8 = torch.from_numpy(a).to(self.device, non_blocking=True).permute(2, 0, 1)
        H, W = int(u8.shape[1]), int(u8.shape[2])
        self._a, self._u8 = a, u8
        t = clock.mark("upload", t)
        x = TF.normalize(TF.resize(u8.float().div(255), [self.frame, self.frame])[None], IMAGENET_MEAN, IMAGENET_STD)
        t = clock.mark("preprocess", t)
        with torch.inference_mode():
            layers, pred_masks = self._detect(x)
            logits = average_last_layers({"aux_outputs": [{"pred_logits": layers[0].float()}],
                                          "pred_logits": layers[1].float()})[0]
        t = clock.mark("forward", t)
        # selection and deduplication on fixed-size tensors, fetched with the masks' support boxes in one host copy:
        # top-50 (sorted, so the kept detections are a prefix), then the distinct keys q * 2 + refined
        C = int(logits.shape[1])
        NS = NUM_SELECT
        vals, idx = torch.topk(logits.sigmoid().flatten(), NS)
        keep = vals > SCORE_THRESHOLD
        q, lab = idx // C, idx % C
        sel_score = vals >= self.score_min
        Qn = int(pred_masks.shape[1])
        BIG = 2 * Qn + 2
        key = torch.where(keep, q * 2 + sel_score.long(), torch.full_like(q, BIG))
        skey, order = torch.sort(key)
        new = torch.ones_like(skey, dtype=torch.bool)
        new[1:] = skey[1:] != skey[:-1]
        new &= skey < BIG
        vid = torch.cumsum(new.long(), 0) - 1
        inv = torch.empty_like(vid)
        inv[order] = vid
        vkey = torch.zeros(NS + 1, dtype=skey.dtype, device=skey.device)
        vkey.scatter_(0, torch.where(new, vid, torch.full_like(vid, NS)), skey)    # slot NS: a dump
        vkey = vkey[:NS]
        lowres_all = pred_masks[0].float()[(vkey // 2).clamp(0, Qn - 1)]
        vsel_all = (vkey % 2).bool()
        pack = torch.cat([keep.sum().view(1), new.sum().view(1), vsel_all.long(), inv,
                          support_boxes(lowres_all).flatten()])
        ph = pack.cpu().numpy()
        k, n = int(ph[0]), int(ph[1])
        selh = ph[2:2 + NS].astype(bool)[:n]
        invh = ph[2 + NS:2 + 2 * NS][:k]
        st = ph[2 + 2 * NS:].reshape(NS, 4)[:n]
        vals, q, lab, inv = vals[:k], q[:k], lab[:k], inv[:k]
        lowres, vsel = lowres_all[:n], vsel_all[:n]
        t = clock.mark("select", t)
        stats = {"patches": 0, "masks": 0}
        with torch.no_grad():
            if self.kernels == "triton":
                win = windows_host(st, int(lowres.shape[1]), int(lowres.shape[2]), H, W)
                rm = self.K.window_masks(lowres, H, W, u8, self.refiner_core, self.mean_std, self.max_patches, stats,
                                         pre=(win, selh), clock=clock, check=check, net_batch=PBR.NET_BATCH)
            else:
                rm = self._masks_reference(lowres, selh, H, W, clock)
        t = time.perf_counter()
        qv = rm["q"][inv]
        full = vals * qv.clamp(min=0)
        # pixel identity from (count, box, two order-independent hashes), checked against the transitions below
        keys = np.concatenate([rm["count"][:, None], rm["bbox"], rm["hash"]], 1)[invh]
        grp = first_occurrence_ids(keys)
        sig = np.concatenate([rm["count"][:, None], rm["bbox"]], 1)[invh].tolist()
        res = {"H": H, "W": W, "labels": lab, "raw": vals, "q": qv, "full": full, "query": q, "inv": invh,
               "t_read": t_read - t0, "group": grp, "patches": stats["patches"], "window_px": rm["window_px"]}
        t = clock.mark("rt_group", t)
        state = self._cpc_launch(res, clock, grp, sig) if self.cpc else None
        trans = rm["finish"](clock)                                   # overlaps the crop encoder on the GPU
        res["transitions"] = trans
        exact, grp2 = {}, []
        for j in invh:
            grp2.append(exact.setdefault(trans[j].tobytes(), len(exact)))
        if grp2 != grp:                                               # a hash collision: redo with exact identity
            self.hash_fallbacks += 1
            res["group"] = grp2
            if self.cpc:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                state = self._cpc_launch(res, clock, grp2, sig)
        if self.cpc:
            res["lite"] = self._cpc_finish(state, clock)
        return res

    def step(self, path, clock: Clock) -> dict:
        """One timed image of the protocol: the pipeline, then scores and categories to the host (the masks are already
        host-side run-length transitions, the CPC records host-side)."""
        r = self(path, clock)
        t0 = time.perf_counter()
        r["host"] = (r["full"].cpu(), r["labels"].cpu(), r["q"].cpu())
        clock.mark("host_copy", t0)
        return {"decode_s": r["t_read"], "patches": r["patches"], "detections": len(r["inv"]),
                "megapixels": r["H"] * r["W"] / 1e6, "window_mpx": r["window_px"] / 1e6}

    # ----------------------------------------------------------------------------------------------- reference masks
    def _masks_reference(self, lowres, refine, H: int, W: int, clock) -> dict:
        """window_masks' interface on the reference path: full-resolution upsample in chunks, post_training/pbr.refine
        and quality.quality, as the Predictor computes them; transitions on the host."""
        dev = lowres.device
        n = int(lowres.shape[0])
        t = time.perf_counter()
        img_t = PBR.image_tensor(self._a, dev)
        net = self.net if isinstance(self.refiner_core, TorchRefiner) else RefinerAsNet(self.refiner_core)
        qv = torch.empty(n, device=dev)
        trans, count, bbox = [], np.zeros(n, np.int64), np.zeros((n, 4), np.int64)
        per = 1 if H * W > BIG_PIXELS else max(1, min(max(n, 1), MEM_BUDGET // max(1, H * W * 4)))
        sel_all = torch.as_tensor(np.asarray(refine, bool), device=dev)
        with _patch_limit(self.max_patches):
            for s in range(0, n, per):
                Z = F.interpolate(lowres[s:s + per, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
                sel = torch.nonzero(sel_all[s:s + per])[:, 0]
                if sel.numel():
                    Z[sel] = PBR.refine(Z[sel], img_t, net)
                qv[s:s + per] = Q.quality(Z)
                for j, m in enumerate((Z > 0).cpu().numpy()):
                    trans.append(mask_transitions(m))
                    ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
                    count[s + j] = int(m.sum())
                    bbox[s + j] = (xs[0], ys[0], xs[-1], ys[-1]) if len(ys) else (W, H, -1, -1)
                del Z
        digest = [hashlib.blake2b(tr.tobytes(), digest_size=16).digest() for tr in trans]
        hashes = np.array([np.frombuffer(d, dtype=np.int64) for d in digest], np.int64).reshape(n, 2)
        clock.mark("reference_masks", t)
        return {"q": qv, "count": count, "bbox": bbox, "hash": hashes, "finish": lambda clock_=None: trans,
                "window_px": 0}

    # ----------------------------------------------------------------------------------------------- CPC
    def _crops(self, boxes: list):
        """Crops of the [x, y, w, h] boxes (CPC's square context crops, 224 px): Triton on the GPU, else PIL."""
        if self.kernels == "triton":
            return self.K.crops_resize(self._u8.permute(1, 2, 0), [CPC.crop_box(b) for b in boxes], CPC.CROP)
        from PIL import Image
        return torch.from_numpy(CPC.crops(Image.fromarray(self._a), boxes)).to(self.device)

    def _encode(self, crops):
        """[CLS, mean patch token] of the crops (launched; read in _cpc_finish)."""
        xb = crops.permute(0, 3, 1, 2).float().div_(255)
        if self.enc_engine is not None:
            return self.enc_engine(((xb - self.cmean) / self.cstd).to(torch.float16))
        dt = torch.float16 if self.device.type == "cuda" else torch.float32     # as post_training/cpc.features
        with torch.inference_mode():
            h = self.encoder.to(dt)(((xb - self.cmean) / self.cstd).to(dt))
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float()

    def _cpc_launch(self, res: dict, clock: Clock, grp: list, sig: list):
        """CPC (post_training/cpc.refine_categories) up to the crop encoder's launch, with the pixel-identity groups
        and the masks' boxes from the mask kernels instead of RLE strings."""
        t = time.perf_counter()
        lab, raw, qv = res["labels"].tolist(), res["raw"].tolist(), res["q"].tolist()
        ncat = self.probe["W"].shape[1]
        recs = [{"image_id": 0, "category": int(c), "segmentation": {"counts": f"m{grp[j]}"}, "score": float(s),
                 "q": float(e), "_row": j} for j, (c, s, e) in enumerate(zip(lab, raw, qv)) if 0 <= int(c) < ncat]
        if not recs:
            clock.mark("cpc_select", t)
            return None
        img, rle, index = CPC.unique_masks(recs)
        A = CPC._arrays(recs, index)
        top = np.zeros(len(img))
        np.maximum.at(top, A["m"], A["s"])
        keep = sorted(sorted(range(len(img)), key=lambda m: -top[m])[:CPC.TOPN])
        first = {}
        for r in recs:
            first.setdefault(r["segmentation"]["counts"], r["_row"])
        rows_k = [first[rle[m]["counts"]] for m in keep]
        boxes = [[0.0, 0.0, 0.0, 0.0] if sig[j][0] == 0 else                # pycocotools toBbox: [x, y, w, h]
                 [float(sig[j][1]), float(sig[j][2]), float(sig[j][3] - sig[j][1] + 1),
                  float(sig[j][4] - sig[j][2] + 1)] for j in rows_k]
        t = clock.mark("cpc_select", t)
        crops = self._crops(boxes)
        t = clock.mark("cpc_crop", t)
        Xg = self._encode(crops)
        return {"recs": recs, "img": img, "index": index, "A": A, "keep": keep, "Xg": Xg, "ncat": ncat, "t": t}

    def _cpc_finish(self, state, clock: Clock) -> list[dict]:
        """The probe and the regime's update (soft fusion or the disagreement gate), as refine_categories."""
        if state is None:
            return []
        recs, img, index, A, keep, ncat = (state[k] for k in ("recs", "img", "index", "A", "keep", "ncat"))
        X = state["Xg"].cpu().numpy().astype(np.float16)
        t = clock.mark("cpc_encode", state["t"])
        P = np.zeros((len(img), ncat), np.float32)
        P[np.asarray(keep, np.int64)] = CPC.posterior(self.probe, X)
        if self.regime == "soft":
            kept = np.zeros(len(img), bool)
            kept[keep] = True
            out = CPC.soft_fusion(recs, A, P)
            for k in np.nonzero(~kept[A["m"]])[0]:
                out[k]["score"] = float(A["s"][k] * A["e"][k])          # a mask not encoded keeps its Full score
            out = out[:len(recs)] + [r for r in out[len(recs):] if kept[index[(0, r["segmentation"]["counts"])]]]
        else:
            out = CPC.gate(recs, A, P)
        clock.mark("cpc_fuse", t)
        return out

    # ----------------------------------------------------------------------------------------------- results
    def records(self, res: dict, image_id: int = 0) -> list[dict]:
        """COCO results of one image (masks as compressed RLE): the CPC-revised detections when CPC is on, else the
        Full detections (score = raw score x Q)."""
        H, W, grp, inv = res["H"], res["W"], res["group"], res["inv"]
        first: dict = {}
        for j, g in enumerate(grp):
            first.setdefault(g, j)
        cache: dict = {}

        def seg(g):
            if g not in cache:
                cache[g] = rle_compressed(res["transitions"][inv[first[g]]], H, W)
            return cache[g]
        if self.cpc:
            return [{"image_id": image_id, "category_id": self.category_ids[int(r["category"])],
                     "segmentation": seg(int(r["segmentation"]["counts"][1:])), "score": float(r["score"])}
                    for r in res.get("lite", [])]
        out = []
        for j, (c, s) in enumerate(zip(res["labels"].tolist(), res["full"].tolist())):
            if 0 <= c < self.num_classes:
                out.append({"image_id": image_id, "category_id": self.category_ids[c], "segmentation": seg(grp[j]),
                            "score": float(s)})
        return out

    def predict_split(self, split, log_every: int = 200) -> list[dict]:
        """COCO results for every image of a split folder (the operating point's AP)."""
        coco = json.loads((Path(split) / "_annotations.coco.json").read_text())
        out = []
        for i, im in enumerate(coco["images"], 1):
            out += self.records(self(Path(split) / im["file_name"]), int(im["id"]))
            if log_every and i % log_every == 0 and self.log:
                self.log(f"  {i}/{len(coco['images'])} images")
        return out

    # ----------------------------------------------------------------------------------------------- verification
    def verify(self, paths) -> dict:
        """The GPU kernels against the reference path on the same detector outputs and engines: masks, groups, Q,
        scores and CPC records per image (the kernels' internal checks run too). Needs kernels="triton"."""
        if self.kernels != "triton":
            raise ValueError("verify compares the Triton kernels with the reference path; use kernels='triton'")
        out = {"images": 0, "detections": 0, "detections_equal": 0, "masks": 0, "masks_differing": 0,
               "mask_pixels_differing": 0, "groups_equal": 0, "cpc_equal": 0, "max_abs_q": 0.0, "max_abs_score": 0.0}
        for p in paths:
            a = self(p, check=True)
            self.kernels = "torch"
            try:
                b = self(p)
            finally:
                self.kernels = "triton"
            out["images"] += 1
            same = bool(torch.equal(a["labels"], b["labels"]) and torch.equal(a["raw"], b["raw"]))
            out["detections"] += len(a["inv"])
            out["detections_equal"] += len(a["inv"]) if same else 0
            if not same:
                continue
            for j in range(len(a["inv"])):
                ta, tb = a["transitions"][a["inv"][j]], b["transitions"][b["inv"][j]]
                out["masks"] += 1
                if not np.array_equal(ta, tb):
                    out["masks_differing"] += 1
                    from pycocotools import mask as mu
                    ma = mu.decode(rle_compressed(ta, a["H"], a["W"])).astype(bool)
                    mb = mu.decode(rle_compressed(tb, b["H"], b["W"])).astype(bool)
                    out["mask_pixels_differing"] += int((ma != mb).sum())
            out["groups_equal"] += int(a["group"] == b["group"])
            if len(a["inv"]):
                out["max_abs_q"] = max(out["max_abs_q"], float((a["q"] - b["q"]).abs().max()))
                out["max_abs_score"] = max(out["max_abs_score"], float((a["full"] - b["full"]).abs().max()))
            if self.cpc:
                la, lb = a.get("lite", []), b.get("lite", [])
                out["cpc_equal"] += int(len(la) == len(lb) and all(
                    x["category"] == y["category"] and x["segmentation"] == y["segmentation"]
                    and abs(x["score"] - y["score"]) <= 1e-5 for x, y in zip(la, lb)))
        return out
