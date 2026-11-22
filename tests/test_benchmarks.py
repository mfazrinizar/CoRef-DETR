# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CPU tests of the latency benchmark (no TensorRT, no GPU): the timing protocol, the export split of the detector,
the post-detector helpers, the pipeline's PyTorch path against the Predictor, and the Triton kernels through Triton's
interpreter."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

import coref_detr
from coref_detr.benchmarks import postprocess as PP
from coref_detr.benchmarks import protocol as P
from coref_detr.benchmarks.engines import MissingDependency, parse_trtexec, trtexec_commands

pytestmark = pytest.mark.filterwarnings("ignore:The given NumPy array is not writable")
HAS_TRT = importlib.util.find_spec("tensorrt") is not None
HAS_ONNX = importlib.util.find_spec("onnx") is not None


# ------------------------------------------------------------------------------------------------------- protocol
def test_summary_statistics():
    v = [0.010, 0.020, 0.030, 0.040, 0.100]
    s = P.summary(v)
    assert s["n"] == 5
    assert s["median_ms"] == pytest.approx(30.0) and s["mean_ms"] == pytest.approx(40.0)
    assert s["p90_ms"] == pytest.approx(1000 * float(np.quantile(v, 0.9)))      # linear interpolation: 76 ms
    assert P.summary([])["n"] == 0


def test_clock_marks_only_when_profiling():
    calls = []
    c = P.Clock(profile=False, synchronize=lambda: calls.append(1))
    c.mark("a", time.perf_counter())
    assert c.t == {} and calls == []
    c = P.Clock(profile=True, synchronize=lambda: calls.append(1))
    t = c.mark("a", time.perf_counter())
    c.mark("a", t)
    assert set(c.t) == {"a"} and len(calls) == 2


def test_time_images_follows_the_protocol(tmp_path):
    paths = []
    for i in range(14):
        p = tmp_path / f"{i:02d}.bin"
        p.write_bytes(b"x")
        paths.append(p)
    calls = []

    def step(path, clock):
        calls.append((path.name, clock.profile))
        t = time.perf_counter()
        time.sleep(0.003)
        clock.mark("work", t)
        return {"decode_s": 0.001, "detections": 3}
    out = P.time_images(step, paths, warmup=3, n=10, buffer_s=0.0, passes=("back_to_back", "buffered", "profiled"),
                        monitor=False, log=None)
    assert [c[0] for c in calls[:3]] == ["00.bin", "01.bin", "02.bin"]          # warm-up images first, untimed
    assert len(calls) == 3 + 3 * 10 and out["files_prewarmed"] == 13
    assert out["images"] == [f"{i:02d}.bin" for i in range(3, 13)]
    bb = out["passes"]["back_to_back"]
    assert bb["total"]["n"] == 10 and bb["decode"]["median_ms"] == pytest.approx(1.0)
    assert bb["method"]["median_ms"] == pytest.approx(bb["total"]["median_ms"] - 1.0, abs=1e-6)
    assert bb["method"]["median_ms"] >= 1.5 and bb["per_image_mean"]["detections"] == 3
    assert "stages" not in bb and out["passes"]["profiled"]["stages"]["work"]["n"] == 10
    assert all(not prof for _, prof in calls[3:23]) and all(prof for _, prof in calls[23:])
    assert bb["throttle"] == {"available": False}
    with pytest.raises(ValueError):
        P.time_images(step, paths, warmup=3, n=2, passes=("bogus",), monitor=False, log=None)


def test_read_rgb_and_split_order(tmp_path):
    rgb = (np.random.default_rng(0).random((20, 30, 3)) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(tmp_path / "b.png")
    Image.fromarray(rgb[..., 0]).save(tmp_path / "a.png")                     # grayscale: refused
    assert np.array_equal(P.read_rgb(tmp_path / "b.png"), rgb)
    with pytest.raises(ValueError):
        P.read_rgb(tmp_path / "a.png")
    ann = {"images": [{"id": 1, "file_name": "b.png"}, {"id": 2, "file_name": "a.png"}]}
    (tmp_path / "_annotations.coco.json").write_text(json.dumps(ann))
    assert [p.name for p in P.split_images(tmp_path)] == ["b.png", "a.png"]
    assert [p.name for p in P.split_images(tmp_path, 1)] == ["b.png"]


def test_monitors_and_anchor_without_gpu(monkeypatch):
    th = P.ThrottleMonitor(index=10_000)                                      # no such device: unavailable, no error
    with th:
        pass
    assert th.summary()["available"] is False
    monkeypatch.setattr(P, "_smi_query", lambda fields: [])
    env = P.environment("cpu")
    assert env["torch"] == torch.__version__ and env["nvidia_smi"] is None
    lock = P.ClockLock(enabled=False)
    with lock:
        pass
    assert lock.log == {}
    r = P.resnet50_anchor("cpu", n=2, warmup=1)
    assert r["n"] == 2 and r["median_ms"] > 0


class _FakeNVML:
    """A board whose energy counter reads 1,000 mJ at the start of a pass and 3,000 mJ at its end, at 50 W."""

    def __init__(self):
        self.counter = [1_000, 3_000]

    def nvmlDeviceGetTotalEnergyConsumption(self, dev, ref):
        ref._obj.value = self.counter.pop(0)
        return 0

    def nvmlDeviceGetPowerUsage(self, dev, ref):
        ref._obj.value = 50_000
        return 0

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, dev, ref):
        ref._obj.value = 0x4
        return 0

    def nvmlDeviceGetClockInfo(self, dev, kind, ref):
        ref._obj.value = 1_200 if kind == 0 else 5_000
        return 0

    def nvmlDeviceGetTemperature(self, dev, kind, ref):
        ref._obj.value = 60
        return 0

    def nvmlDeviceGetName(self, dev, buf, size):
        buf.value = b"Tesla T4"
        return 0

    def nvmlDeviceGetEnforcedPowerLimit(self, dev, ref):
        ref._obj.value = 70_000
        return 0


class _FakeMonitor(P.ThrottleMonitor):
    @staticmethod
    def _open(index):
        return _FakeNVML(), None, True


def test_energy_over_the_timed_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "_DEVICES", {})
    th = _FakeMonitor(index=0, every=0.01)
    with th:
        time.sleep(0.05)
    s = th.summary()
    assert s["energy_api_ok"] and s["energy_source"] == "nvml_total_energy" and s["energy_j"] == pytest.approx(2.0)
    assert s["energy_used_j"] == s["energy_j"] and s["mean_power_w"] == pytest.approx(2.0 / s["window_s"])
    assert s["power_w_median"] == 50.0 and s["energy_trapz_j"] == pytest.approx(50.0 * s["window_s"])
    assert s["nvml_device"]["name"] == "Tesla T4" and s["nvml_device"]["power_limit_w"] == 70.0
    assert s["reasons"] == ["sw_power_cap"] and s["energy_nvml_rc"] == [0, 0]
    monkeypatch.setattr(P, "ThrottleMonitor", _FakeMonitor)                  # J per image in the protocol's pass
    paths = [tmp_path / f"{i}.bin" for i in range(5)]
    for p in paths:
        p.write_bytes(b"x")
    lines = []
    out = P.time_images(lambda path, clock: {"decode_s": 0.0}, paths, warmup=1, n=4, synchronize=lambda: None,
                        log=lines.append)
    assert out["passes"]["back_to_back"]["energy_j_per_image"] == pytest.approx(0.5)
    assert "0.50 J/image" in lines[0]


# ------------------------------------------------------------------------------------------------------- engines
def test_trtexec_commands_are_the_papers():
    build, bench = trtexec_commands("m.onnx", "m.engine", "t.json")
    assert build == ["trtexec", "--onnx=m.onnx", "--saveEngine=m.engine", "--memPoolSize=workspace:4096",
                     "--skipInference", "--device=0", "--fp16"]
    assert bench == ["trtexec", "--loadEngine=m.engine", "--warmUp=500", "--duration=10", "--avgRuns=1000",
                     "--device=0", "--useCudaGraph", "--useSpinWait", "--exportTimes=t.json"]
    assert "--fp16" not in trtexec_commands("m.onnx", "m.engine", fp16=False)[0]
    text = ("[I] H2D Latency: min = 0.330078 ms, median = 0.334961 ms\n"
            "[I] Throughput: 119.656 qps\n[I] Latency: min = 9.05774 ms, max = 9.76953 ms, mean = 9.33875 ms, "
            "median = 9.34546 ms, percentile(90%) = 9.50977 ms\n[I] GPU Compute Time: min = 8.07324 ms, max = "
            "8.77734 ms, mean = 8.34811 ms, median = 8.35645 ms, percentile(90%) = 8.52246 ms, percentile(95%) = "
            "8.53076 ms, percentile(99%) = 8.56738 ms\n")
    s = parse_trtexec(text)
    assert s["gpu_compute_median_ms"] == 8.35645 and s["gpu_compute_p90_ms"] == 8.52246
    assert s["latency_median_ms"] == 9.34546 and s["throughput_qps"] == 119.656
    assert s["h2d_median_ms"] == 0.334961


@pytest.mark.skipif(HAS_TRT, reason="TensorRT is installed")
def test_tensorrt_entry_points_fail_clearly(tmp_path, monkeypatch, capsys):
    from coref_detr.benchmarks import cli
    from coref_detr.benchmarks.engines import EngineRunner, build_engine, require_tensorrt, run_trtexec
    with pytest.raises(MissingDependency, match="TensorRT is not installed"):
        require_tensorrt()
    with pytest.raises(MissingDependency):
        EngineRunner(tmp_path / "x.engine")
    with pytest.raises(MissingDependency):
        build_engine(tmp_path / "x.onnx", tmp_path / "x.engine")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("TRTEXEC", raising=False)
    with pytest.raises(MissingDependency, match="trtexec was not found"):
        run_trtexec(tmp_path / "x.onnx", tmp_path)
    assert cli.main(["engine", "--engine", str(tmp_path / "x.engine")]) == 2
    assert "TensorRT is not installed" in capsys.readouterr().err


@pytest.mark.skipif(HAS_ONNX, reason="onnx is installed")
def test_onnx_export_fails_clearly(tmp_path):
    from coref_detr.benchmarks.export import export_onnx
    with pytest.raises(MissingDependency, match="onnx"):
        export_onnx(torch.nn.Identity(), (torch.zeros(1),), tmp_path / "x.onnx", ["x"], ["y"])


# ------------------------------------------------------------------------------------------------------- export split
def test_detector_split_equals_eager_forward():
    from coref_detr.benchmarks.export import aa_resample_matrix, detect_split
    from coref_detr.models import build_detector
    from coref_detr.post_training.proposals import TAU
    torch.manual_seed(0)
    model = build_detector("coref", num_classes=3, proposal_iou_threshold=TAU).eval()
    x = torch.randn(1, 3, model.frame, model.frame)
    with torch.no_grad():
        out = model(x)
        ref = [out["aux_outputs"][-1]["pred_logits"], out["pred_logits"], out["pred_masks"]]
        (l3, l4), masks = detect_split(model, x)                              # engine A -> P -> engine B, eager front
        for got, want in zip((l3, l4, masks), ref):
            assert torch.equal(got, want)
        (l3, l4), masks = detect_split(model, x, matrix=True)                 # the export-safe front
        for got, want in zip((l3, l4, masks), ref):
            assert float((got - want).abs().max()) < 1e-3
    img = torch.randn(1, 3, 576, 576, dtype=torch.float64)
    A = torch.from_numpy(aa_resample_matrix(576, 384))
    ref = F.interpolate(img, size=(384, 384), mode="bilinear", align_corners=False, antialias=True)
    assert float((torch.einsum("oh,bchw,pw->bcop", A, img, A) - ref).abs().max()) < 1e-12


def test_onnx_export_matches_pytorch(tmp_path):
    """Engines A and B in onnxruntime against the PyTorch wrappers (runs where onnx and onnxruntime are installed)."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from coref_detr.benchmarks import export as E
    from coref_detr.models import build_detector
    from coref_detr.post_training.proposals import TAU
    torch.manual_seed(0)
    model = build_detector("coref", num_classes=3, proposal_iou_threshold=TAU).eval()
    E.export_detector(model, tmp_path, "det")
    sa = ort.InferenceSession(str(tmp_path / "det_A.onnx"), providers=["CPUExecutionProvider"])
    sb = ort.InferenceSession(str(tmp_path / "det_B.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in sa.get_inputs()] == ["image"]                    # the graph depends on the image
    assert [i.name for i in sb.get_inputs()] == ["src", "idx"]               # pos is unused by the decoder
    x = torch.randn(1, 3, model.frame, model.frame)
    ya = [torch.from_numpy(v) for v in sa.run(None, {"image": x.numpy()})]
    with torch.no_grad(), E.matrix_front(model):
        ref = E.DetectorFront(model)(x)
        for got, want in zip(ya, ref):
            assert float((got - want).abs().max()) < 1e-3
        idx = E.select_proposals(model, *ya[2:])
        assert torch.equal(idx, E.select_proposals(model, *ref[2:]))
        yb = sb.run(None, {"src": ya[0].numpy(), "idx": idx.numpy()})
        for got, want in zip(yb, E.DetectorHeads(model)(ya[0], ya[1], idx)):
            assert float(np.abs(got - want.numpy()).max()) < 1e-3
    for f in tmp_path.glob("*.onnx"):
        f.unlink()


@pytest.mark.parametrize("eager", [False, True], ids=["export_path", "eager"])
def test_single_artifact_matches_pytorch(tmp_path, eager):
    """The single artifact (trtexec's export path, or the CUDA-event columns' eager forward; native top-k) in
    onnxruntime against the eager forward."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from coref_detr.benchmarks import export as E
    from coref_detr.models import build_detector
    torch.manual_seed(0)
    model = build_detector("coref", num_classes=3).eval()
    E.export_single(model, tmp_path / "single.onnx", eager=eager)
    s = ort.InferenceSession(str(tmp_path / "single.onnx"), providers=["CPUExecutionProvider"])
    assert [o.name for o in s.get_outputs()] == ["dets", "labels", "masks"]
    x = torch.randn(1, 3, model.frame, model.frame)
    got = s.run(None, {"input": x.numpy()})
    with torch.no_grad(), E.native_topk(model):
        out = model(x)
    for g, key in zip(got, ("pred_boxes", "pred_logits", "pred_masks")):
        assert float(np.abs(g - out[key].numpy()).max()) < 1e-3
    (tmp_path / "single.onnx").unlink()


# ------------------------------------------------------------------------------------------------------- helpers
def test_maxp_keep_matches_pbr_subsampling():
    counts = np.array([0, 3, 64, 65, 200, 1, 32, 33])
    for maxp in (64, 32):
        ref, off = [], 0
        for c in counts:                                                       # post_training/pbr.refine's loop
            if c > maxp:
                ref.append(off + np.linspace(0, c - 1, maxp).astype(int))
            elif c:
                ref.append(off + np.arange(c))
            off += int(c)
        assert np.array_equal(PP.maxp_keep(counts, maxp), np.concatenate(ref))


def test_windows_contain_every_positive_pixel():
    g = torch.Generator().manual_seed(0)
    for H, W in ((97, 130), (300, 211), (40, 41)):
        lowres = torch.randn(6, 36, 36, generator=g) - 2.0
        lowres[0] = -1.0                                                      # an empty mask
        st = PP.support_boxes(lowres).numpy()
        win = PP.windows_host(st, 36, 36, H, W)
        full = F.interpolate(lowres[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0
        assert win[0].tolist() == [0, 0, 0, 0]
        for k in range(1, 6):
            y0, x0, h, w = win[k]
            assert y0 % PP.CELL == 0 and x0 % PP.CELL == 0
            inside = torch.zeros(H, W, dtype=torch.bool)
            inside[y0:y0 + h, x0:x0 + w] = True
            assert not bool((full[k] & ~inside).any())
            if st[k, 1] >= 0:
                a, b = PP.span(int(st[k, 0]), int(st[k, 1]), 36, H)
                assert y0 <= a and y0 + h - 1 >= b


def test_transitions_give_coco_rle():
    from pycocotools import mask as mu
    rng = np.random.default_rng(0)
    for shape in ((7, 9), (64, 48), (1, 5)):
        for p in (0.0, 0.3, 1.0):
            m = rng.random(shape) < p
            want = mu.encode(np.asfortranarray(m.astype(np.uint8)))
            got = PP.rle_compressed(PP.mask_transitions(m), *shape)
            assert got["counts"] == want["counts"].decode() and list(got["size"]) == list(want["size"])
    assert PP.first_occurrence_ids(np.array([[3, 1], [2, 2], [3, 1], [0, 0], [2, 2]])) == [0, 1, 0, 2, 1]


def test_pil_crop_resize_is_bit_exact():
    rng = np.random.default_rng(1)
    img = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
    pil = Image.fromarray(img)
    t = torch.from_numpy(img)
    for box in ((5, 7, 45, 47), (-10, -6, 30, 34), (50, 30, 95, 75), (0, 0, 80, 60), (20, 10, 22, 12),
                (10, 0, 11, 150)):                                               # the last: Pillow's tall-image order
        want = np.asarray(pil.crop(box).resize((24, 24), Image.BICUBIC))
        assert np.array_equal(PP.pil_crop_resize(t, box, 24).numpy(), want), box


# ------------------------------------------------------------------------------------------------------- pipeline
@pytest.fixture(scope="module")
def system(tmp_path_factory):
    """A random detector checkpoint (3 categories; stored in FP16 to keep the file small), refiner, probe (DINOv2-S
    features) and a small image; the checkpoint is deleted after the module."""
    from coref_detr.models import build_detector
    from coref_detr.post_training.pbr import BoundaryRefiner
    tmp = tmp_path_factory.mktemp("system")
    torch.manual_seed(1)
    m = build_detector("coref", num_classes=3)
    with torch.no_grad():                    # two tied class rows: shared queries; low scores: some unrefined
        m.class_embed.weight[1] = m.class_embed.weight[0]
        m.class_embed.bias.copy_(torch.tensor([-4.8, -5.0, -8.0, -10.0]))
    state = {k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}
    torch.save({"model": state, "arch": "coref", "num_classes": 3,
                "categories": [{"id": 1}, {"id": 2}, {"id": 5}]}, tmp / "det.pth")
    del m, state
    r = BoundaryRefiner()
    torch.nn.init.normal_(r.head.weight, 0, 0.5)
    torch.nn.init.normal_(r.head.bias, 0, 0.5)
    torch.save({"state": r.state_dict()}, tmp / "pbr.pth")
    rng = np.random.default_rng(0)
    np.savez(tmp / "probe.npz", W=rng.normal(0, 1, (768, 3)).astype(np.float32), b=np.zeros(3, np.float32),
             mu=np.zeros(768, np.float32), sd=np.ones(768, np.float32))
    Image.fromarray((rng.random((64, 96, 3)) * 255).astype(np.uint8)).save(tmp / "img.png")
    yield tmp
    (tmp / "det.pth").unlink(missing_ok=True)


@pytest.mark.parametrize("regime", ["gate", "soft", None])
def test_pipeline_torch_path_equals_predictor(system, monkeypatch, regime):
    import coref_detr.benchmarks.pipeline as BP
    import coref_detr.models.dinov2 as D
    from coref_detr.inference import Predictor
    tmp_path = system
    torch.manual_seed(2)
    enc = D.Dinov2Encoder("small").eval()                                    # a random crop encoder for both
    monkeypatch.setattr(D, "dinov2_base", lambda *a, **k: enc)
    monkeypatch.setattr(BP, "load_crop_encoder", lambda *a, **k: enc)
    probe = tmp_path / "probe.npz" if regime else None
    want = Predictor(tmp_path / "det.pth", refiner=tmp_path / "pbr.pth", probe=probe, regime=regime,
                     device="cpu")(tmp_path / "img.png", 7)
    pipe = BP.RealTimePipeline(tmp_path / "det.pth", tmp_path / "pbr.pth", probe, regime=regime, device="cpu",
                               backend="torch")
    assert pipe.kernels == "torch" and pipe.cpc == bool(regime)
    res = pipe(tmp_path / "img.png")
    assert len(set(res["inv"].tolist())) < len(res["inv"])                  # detections share masks
    assert 0 < int((res["raw"] >= 0.02).sum()) < len(res["inv"])             # refined and unrefined detections
    got = pipe.records(res, 7)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g["image_id"] == w["image_id"] and g["category_id"] == w["category_id"]
        assert g["segmentation"]["counts"] == w["segmentation"]["counts"]
        assert g["score"] == pytest.approx(w["score"], rel=1e-6, abs=1e-9)
    timed = pipe.step(tmp_path / "img.png", P.Clock(True))
    assert timed["detections"] == len(res["inv"]) and timed["decode_s"] > 0


def test_pipeline_rejects_bad_settings(system):
    from coref_detr.benchmarks.pipeline import RealTimePipeline
    tmp_path = system
    with pytest.raises(ValueError, match="CUDA"):
        RealTimePipeline(tmp_path / "det.pth", tmp_path / "pbr.pth", device="cpu", backend="tensorrt")
    with pytest.raises(ValueError, match="FP32"):
        RealTimePipeline(tmp_path / "det.pth", tmp_path / "pbr.pth", device="cpu", backend="torch", precision="fp16")


def test_cli_e2e_on_cpu(system, tmp_path, monkeypatch):
    from coref_detr.benchmarks import cli
    split = tmp_path / "split"
    split.mkdir()
    rng = np.random.default_rng(3)
    images, anns = [], []
    for i in range(3):
        Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(split / f"{i}.jpg")
        images.append({"id": i + 1, "file_name": f"{i}.jpg", "height": 48, "width": 64})
        anns.append({"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": [8, 8, 20, 16], "area": 320,
                     "iscrowd": 0, "segmentation": [[8, 8, 28, 8, 28, 24, 8, 24]]})
    cats = [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}, {"id": 5, "name": "c"}]
    (split / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                              "categories": cats}))
    monkeypatch.setattr(P, "_smi_query", lambda fields: [])
    out = tmp_path / "res.json"
    rc = cli.main(["e2e", "--detector", str(system / "det.pth"), "--refiner", str(system / "pbr.pth"),
                   "--backend", "torch", "--device", "cpu", "--split", str(split), "--warmup", "1", "--n", "2",
                   "--passes", "back_to_back,profiled", "--buffer", "0", "--no-anchor", "--predictions",
                   str(tmp_path / "preds.json"), "--eval", "--out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text())
    lat = res["latency"]
    assert lat["warmup"] == 1 and lat["n"] == 2 and lat["images"] == ["1.jpg", "2.jpg"]
    assert set(lat["passes"]) == {"back_to_back", "profiled"}
    assert {"forward", "select", "decode"} <= set(lat["passes"]["profiled"]["stages"])
    assert res["pipeline"]["backend"] == "torch" and res["pipeline"]["pbr"]["max_patches"] == 64
    assert "AP" in res["ap"] and json.loads((tmp_path / "preds.json").read_text())


# ------------------------------------------------------------------------------------------------------- Triton
INTERPRETER_SCRIPT = r'''
import builtins, os, sys
os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
import triton.language as tl
import triton.language.extra.libdevice as LD
LD.mul_rn = lambda a, b, **k: a * b                  # the interpreter has no libdevice; numpy does not contract
LD.sub_rn = lambda a, b, **k: a - b
LD.exp = lambda a, **k: tl.exp(a)
from pathlib import Path
from PIL import Image
import coref_detr.benchmarks.kernels as K
import coref_detr.benchmarks.pipeline as BP
import coref_detr.models.dinov2 as D
from coref_detr.benchmarks import postprocess as PP
from pycocotools import mask as mu


def _range(*args):                                   # runtime loop bounds arrive as wrapped scalars
    out = []
    for x in args:
        out.append(int(x) if isinstance(x, (int, np.integer)) else
                   int(np.asarray(getattr(getattr(x, "handle", x), "data", x)).reshape(-1)[0]))
    return builtins.range(*out)


K.range = _range
tmp = Path(sys.argv[1])
rng = np.random.default_rng(5)
# 1. CPC crops: Pillow-exact
img = (rng.random((50, 70, 3)) * 255).astype(np.uint8)
boxes = [(4, 6, 40, 42), (-12, -8, 30, 34), (40, 20, 90, 70), (10, 10, 13, 13)]
got = K.crops_resize(torch.from_numpy(img), boxes, 32).numpy()
pil = Image.fromarray(img)
for j, b in enumerate(boxes):
    assert np.array_equal(got[j], np.asarray(pil.crop(b).resize((32, 32), Image.BICUBIC))), b
# 2. the shared run-length output step
masks = torch.from_numpy(rng.random((4, 23, 31)) < 0.4)
masks[1] = False
masks[2, 5:9, 3:30] = True
for m, tr in zip(masks.numpy(), K.gpu_rle(masks)):
    want = mu.encode(np.asfortranarray(m.astype(np.uint8)))["counts"].decode()
    assert PP.rle_compressed(tr, 23, 31)["counts"] == want
# 3. the pipeline: Triton kernels against the reference path on the same detector outputs
torch.manual_seed(2)
enc = D.Dinov2Encoder("small").eval()
BP.load_crop_encoder = lambda *a, **k: enc
pipe = BP.RealTimePipeline(tmp / "det.pth", tmp / "pbr.pth", tmp / "probe.npz", regime="gate", device="cpu",
                           backend="torch", kernels="triton")
a = pipe(tmp / "img.png")
pipe.kernels = "torch"
b = pipe(tmp / "img.png")
assert torch.equal(a["labels"], b["labels"]) and torch.equal(a["raw"], b["raw"])
assert a["patches"] > 0 and len(set(a["inv"].tolist())) < len(a["inv"])
for j in range(len(a["inv"])):
    assert np.array_equal(a["transitions"][a["inv"][j]], b["transitions"][b["inv"][j]]), j
assert float((a["q"] - b["q"]).abs().max()) < 1e-5 and a["group"] == b["group"]
assert [(r["category"], r["segmentation"]) for r in a["lite"]] == \
    [(r["category"], r["segmentation"]) for r in b["lite"]]
assert max(abs(x["score"] - y["score"]) for x, y in zip(a["lite"], b["lite"])) < 1e-5
print("OK", len(a["inv"]), a["patches"])
'''


def test_triton_kernels_in_interpreter(system, tmp_path):
    triton = pytest.importorskip("triton")
    if int(triton.__version__.split(".")[0]) < 3:
        pytest.skip("Triton's interpreter mode needs Triton >= 3")
    script = tmp_path / "interpret.py"
    script.write_text(INTERPRETER_SCRIPT)
    src = str(Path(coref_detr.__file__).resolve().parents[1])
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    p = subprocess.run([sys.executable, str(script), str(system)], capture_output=True, text=True, env=env,
                       timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]
    assert p.stdout.strip().startswith("OK")
