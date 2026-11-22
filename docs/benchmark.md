# Latency benchmark

This document describes how the paper measured latency (Table 6, Fig. 1, and parts (b) and (c) of Supplementary
Table S1) and how to repeat the measurements with `coref-detr-benchmark` (package `coref_detr.benchmarks`).

```bash
pip install -e ".[benchmark]"         # onnx, TensorRT 10 (Python), Triton (Linux)
coref-detr-benchmark --help           # the protocol in brief and the subcommands
```

- [1. Hardware and software](#1-hardware-and-software)
- [2. The shared latency protocol](#2-the-shared-latency-protocol)
- [3. What runs inside "method" for CoRef-DETR](#3-what-runs-inside-method-for-coref-detr)
- [4. Agreement with the PyTorch predictor](#4-agreement-with-the-pytorch-predictor)
- [5. Engine-only latency](#5-engine-only-latency)
- [6. How the competing methods were timed](#6-how-the-competing-methods-were-timed)
- [7. Reproducing Table 6](#7-reproducing-table-6)
- [8. Output files](#8-output-files)
- [9. Repeating the measurements](#9-repeating-the-measurements)

## 1. Hardware and software

| item | setting |
|---|---|
| GPU | one NVIDIA T4 (16 GB, 70 W power cap; maximum clocks 1,590 MHz SM, 5,001 MHz memory), cloud sessions |
| driver | 580.159.04 (recorded in the trtexec session) |
| TensorRT | 10.16.1.11: Python wheels `tensorrt-cu12`, `tensorrt-cu12-libs`, `tensorrt-cu12-bindings`; `trtexec` of the same release |
| PyTorch | 2.11.0 with CUDA 12.8; Triton 3.6 (the GPU kernels) |
| ONNX | `torch.onnx.export` (TorchScript exporter), opset 17; onnx 1.22.0 |
| batch | 1 everywhere |

For the exact versions:

```bash
pip install -e ".[benchmark]" tensorrt-cu12==10.16.1.11 tensorrt-cu12-libs==10.16.1.11 \
    tensorrt-cu12-bindings==10.16.1.11 onnx==1.22.0
```

`trtexec` is not part of the Python wheels; it ships with TensorRT's tar and deb packages (the paper's sessions used
the Debian package `libnvinfer-bin` 10.16.1.11). TensorRT 11 builds strongly typed networks and its `trtexec` rejects
`--fp16`, so the engine-only FP16 numbers need TensorRT 10.

`coref-detr-benchmark env` prints what every result file records: GPU, driver, CUDA, cuDNN, TensorRT, PyTorch, Triton,
onnx, Python, CPU, power limit and clock ceilings.

## 2. The shared latency protocol

Every method in Table 6, CoRef-DETR and the competing methods alike, was timed the same way.

**Images.**
- The test split of a protocol, in the order of its annotation file (`_annotations.coco.json`).
- The comparison between methods uses two lists: the UIIS10K test list (0.31 MP per image on average) and the USIS16K
  test list (2.08 MP). Each method runs the model of the list's protocol.
- Every file is read once before timing (page cache), so no timed image measures the file system.

**Passes.**
- The first 10 images of the list are run untimed (warm-up).
- The next 200 images (images 11 to 210 of the list) are timed one at a time, batch 1, back to back. This is the
  reported pass.
- The paper's sessions also ran the same 200 images with 0.2 s of idle GPU before each image, and once more with
  synchronised stage marks (the profile). Neither enters the paper's tables. `--passes back_to_back,buffered,profiled`
  runs all three.

**Per image.**
- **decode:** the shared JPEG reader (`protocol.read_rgb`: PIL decode to an RGB uint8 array). It is identical for every
  method and timed apart.
- **method:** from the upload of the decoded image to the GPU to the final outputs in host memory: masks as COCO
  run-length transitions, scores, and categories. Pre-processing, engines, PyTorch steps between them and
  post-processing are all inside.
- **total:** decode + method.
- The device is synchronised before and after each image; the clock is `time.perf_counter`.

**Not timed.**
- Reading the file from disk (pre-read).
- Model loading, ONNX export, engine building, CUDA-graph capture, and the warm-up images.
- Turning the run-length transitions into COCO's compressed RLE strings and writing results files.

**Statistics.** Median, mean and 90th percentile (`numpy.quantile`, linear interpolation) of method, decode and
total, in ms. Table 6 reports the median and the p90 of method; Supplementary Table S1 (c) reports median, mean and
p90 of method and of total.

**Clocks and comparability.**
- The GPU clocks were **not locked**: the cloud hosts refused `nvidia-smi --lock-gpu-clocks`.
- During every pass, NVML is polled every 50 ms for the SM and memory clocks, the throttle reasons and the
  temperature (`protocol.ThrottleMonitor`).
- Back to back, the T4 runs at its 70 W power cap (throttle reason `sw_power_cap`); the median SM clock of the timed
  passes behind Table 6 was 810 to 1,455 MHz, depending on the method. Faster pipelines run at higher clocks.
- Every session also times a ResNet-50 anchor: random weights, FP32 eager, batch 1, 224 px, cuDNN autotuning off, 30
  warm-up and 200 timed forwards. Its median was 6.4 to 7.2 ms in the sessions of Table 6.
- The methods ran in separate T4 sessions of the same cloud (CoRef-DETR's operating points of one protocol in one
  session), on the same image lists; the anchor makes the sessions comparable.
- `--lock-clocks` locks the clocks to their maximum where the host allows it (root), and records whether it worked.

**Energy per image (Supplementary Table S22).**
- The same monitor reads the board's NVML total-energy counter (`nvmlDeviceGetTotalEnergyConsumption`) when a pass
  starts and when it ends, and the board power (`nvmlDeviceGetPowerUsage`) at every 50 ms poll.
- `energy_j` is the counter difference over the pass. `energy_j_per_image` divides it by the number of timed images
  (200), so it includes the JPEG decode. `mean_power_w` is `energy_j` / `window_s`.
- `energy_trapz_j` integrates the power samples over the same window. In the sessions of Supplementary Table S22 the
  counter was within 5 % of it. Where a driver does not expose the counter, `energy_used_j` takes the trapezoid and
  `energy_source` says so.
- `nvml_device` records the board's name, PCI bus id and enforced power limit, and whether it is CUDA device 0.
  `coref-detr-benchmark` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (unless it is already set), so that CUDA and NVML
  number the GPUs alike on hosts with several GPUs.
- Supplementary Table S22 uses the back-to-back pass. CoRef-DETR + CPC with FP16 detector engines (the FP16 row of
  Table 6) uses 2.66 J per image on the UIIS10K list and 3.17 J on the USIS16K list, at 64.7 and 57.1 W mean board
  power. The competing methods were measured with the same readings around their own back-to-back passes (Section 6).
  Numbers measured with locked clocks are not comparable with the paper's.

**Environment of the runner.** cuDNN autotuning (`torch.backends.cudnn.benchmark`) on; `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` default to 4.

## 3. What runs inside "method" for CoRef-DETR

`pipeline.RealTimePipeline` runs the pipeline of Table 6. Per image:

| stage | what it computes |
|---|---|
| upload | the uint8 image to the GPU |
| preprocess | / 255, resize to the model frame (576 px, antialiased bilinear), ImageNet normalisation |
| detector | TensorRT **engine A** (image -> projector feature and the inputs of P), then **P** in PyTorch on the GPU, then **engine B** (P's indices -> category logits of the last two decoder layers and the last layer's mask logits) |
| L | the category posteriors of the last two decoder layers averaged (`post_training/layer_average.py`) |
| select | the 50 highest query-category scores above 0.001. Detections that share a query and a refinement decision share a mask, so each distinct (query, refined) mask is processed once |
| masks | GPU kernels (Triton) working inside each mask's window (the box of its positive low-resolution pixels mapped to full resolution, grown by 32 px): bilinear upsample, PBR's boundary cells, patch gathering, the refiner **engine** on every patch of the image at once, the overlap average |
| Q | one fused pass over the whole image per mask: final logits, Q's sums, mask bits, bounding box, pixel-identity hash |
| output | each final mask's COCO run-length transitions, computed inside its window and copied to the host |
| CPC | the three highest-scoring distinct masks: square context crops resized to 224 px on the GPU (Pillow's BICUBIC arithmetic, bit for bit), the crop-encoder **engine** (batch 3), the probe, and the regime's update (`post_training/cpc.py`) |
| host | scores and categories to the host (the CPC records are host-side already) |

**Engines and their settings.**

| engine | input (fixed unless stated) | precision | runs as |
|---|---|---|---|
| A | `image` 1 x 3 x 576 x 576 | FP32 or FP16 | CUDA-graph replay |
| B | `src` (projector feature) and `idx` (P's 100 indices) | as A | CUDA-graph replay |
| refiner | `x` N x 5 x 32 x 32, N from 1 to 1,024 (optimised for 1,024) | FP16 | plain enqueue (dynamic shape) |
| crop encoder | `pixels` 3 x 3 x 224 x 224 (fewer crops are zero-padded) | FP16 | CUDA-graph replay |

- ONNX: opset 17, constant folding, fixed shapes except the refiner's batch (`export.py`).
- Builder: explicit batch, 4 GiB workspace, optimisation level 3, the FP16 flag where FP16 is stated, no precision
  constraints (`engines.build_engine`).
- Engines run on PyTorch's CUDA stream with persistent input and output buffers (`engines.EngineRunner`).
- **P** (proposal selection) keeps a data-dependent number of NMS survivors, so no single engine can hold it exactly.
  The detector is therefore split where P sits; P itself is the released selection
  (`post_training/proposals.py`) on engine A's outputs. Engine B recomputes the encoder-output layers before the
  selection, as the single forward does; only the indices come from P.
- **L** needs the category logits of two decoder layers; engine B outputs both.
- **The DGC front** (antialiased bilinear 576 -> 384 px) has no opset-17 equivalent. Engine A holds it as its exact
  separable resampling matrix, which differs from PyTorch's antialiased resize by float rounding only.

**Operating points of Table 6.**

| row | detector engines | PBR selection | crop encoder |
|---|---|---|---|
| FP32 | FP32 | score >= 0.02, at most 64 patches per mask (the model evaluated in the paper) | DINOv2-B |
| FP16 | FP16 | as FP32 | DINOv2-B |
| + budgeted PBR | FP16 | score >= 0.10, at most 32 patches per mask | DINOv2-B |
| + budgeted PBR + DINOv2-S | FP16 | budgeted | DINOv2-S, with a probe fitted on its features |

The refiner and the crop encoder run as FP16 engines in every row. The faster rows change the system: their AP in
Table 6 is their own test AP, obtained with the same pipeline (`--predictions --eval`).

## 4. Agreement with the PyTorch predictor

The pipeline returns the detections of `coref_detr.inference.Predictor`, up to the following precision differences.

- **The post-detector computation is the same.** On the same detector outputs, the GPU kernels and the reference path
  give:
  - the same masks, bit for bit. The windowed upsample reproduces `F.interpolate`'s arithmetic, and the patch gather
    reproduces the reference's normalisation without fused multiply-adds;
  - the same pixel-identity groups and CPC records;
  - Q within about 2e-7. Q's sums and the overlap average run in another order.

  On 12 validation images per row of Table 6, this gave 600 of 600 bit-identical masks and scores within 2.4e-7.
  `--verify N` repeats the check on your GPU, and the tests repeat it on the CPU.
- **The PyTorch backend gives the predictor's records.** `--backend torch --kernels torch` returns, on the CPU, the
  predictor's records exactly; Full scores differ by the rounding of one float32 product.
- **TensorRT changes the network outputs by its arithmetic.**
  - FP32 engines: float rounding. Run in onnxruntime, the exported graphs agree with PyTorch within about 1e-5
    (engine A), 3e-5 (logits) and 2.4e-4 (mask logits); TensorRT's kernels add their own rounding. A near-tie in P's
    selection can then change a query.
  - On the five test splits, the FP32 pipeline's mask AP is within 0.01 (Full) and 0.04 (CPC) of the paper's tables,
    except CPC on UIIS (+0.31), whose disagreement gate is numerically fragile.
  - FP16 engines change P's selection on most images. Their AP differs from the paper's tables by up to 0.14
    (Table 6 lists each row's own AP).
- **Two details differ by design.**
  - On the GPU, the division by 255 is a multiplication by its float32 reciprocal (PyTorch's arithmetic for a scalar
    divisor), so the detector input differs from the predictor's CPU conversion by at most one unit in the last
    place.
  - The records carry no detector box: the timed end point has none, and the evaluator reads only the masks.

## 5. Engine-only latency

**trtexec (the paper's detector latencies: 5.67 / 8.36 / 14.06 ms).** The single artifact is the detector with
RF-DETR's export semantics:
- native top-k proposals (P off);
- the last decoder layer's boxes, category logits and masks (`dets`, `labels`, `masks`);
- fixed 1 x 3 x 576 x 576 input (384 for the baseline detector).

The DGC front is exported as its matrix. The FP16 engine is built and timed with:

```bash
trtexec --onnx=X.onnx --saveEngine=X.engine --memPoolSize=workspace:4096 --skipInference --device=0 --fp16
trtexec --loadEngine=X.engine --warmUp=500 --duration=10 --avgRuns=1000 --device=0 --useCudaGraph --useSpinWait \
        --exportTimes=times.json
```

The reported number is the median "GPU Compute Time" line. All of the paper's detectors ran in one session.

```bash
coref-detr-benchmark trtexec --system coref --protocol uiis10k --workdir runs/trtexec            # export, build, time
coref-detr-benchmark trtexec --system coref_hr --protocol uiis10k --workdir runs/trtexec
coref-detr-benchmark trtexec --system baseline --protocol uiis10k --workdir runs/trtexec
coref-detr-benchmark trtexec --system coref --protocol uiis10k --workdir runs/trtexec --print-only  # the commands
```

The weights do not change an engine's latency; the paper used the UIIS10K checkpoints (10 categories). Supplementary
Table S1 (b), T4, FP16:

| detector | trtexec |
|---|---|
| baseline, 384 px | 5.67 ms |
| CoRef-DETR (DGC) | 8.36 ms |
| DGC + dense canvas (ablation; not released) | 9.67 ms |
| CoRef-DETR-HR | 14.06 ms |

**CUDA events (the "SAB" columns).** The paper also timed every engine with the single-artifact benchmark code of
RF-DETR's authors ([single_artifact_benchmarking](https://github.com/roboflow/single_artifact_benchmarking); research-use
licence, not redistributed here). Its settings:
- engine execution only, timed with CUDA events;
- one image at a time, with a 0.2 s idle buffer, on unlocked clocks;
- the engine replayed as a captured CUDA graph where the engine allows it;
- the default TensorRT builder settings with the FP16 flag, or none for FP32.

This makes its numbers higher than trtexec's: the GPU clock ramps up after each idle buffer. For CoRef-DETR's detector
the values were 13.24 ms (FP16) and 50.89 ms (FP32); for CoRef-DETR-HR, 20.32 and 70.31 ms (UIIS10K artifacts,
validation images). The detector artifact of these columns is its eager forward (padding mask and the heads of every
decoder layer in the graph), not the export path that trtexec times: `coref-detr-benchmark export --what single_eager`
writes it. `coref-detr-benchmark engine --engine X.engine` follows the same method with its own implementation
(`engines.time_engine`, random inputs: the detector engines have no data-dependent shapes).

**Components.** The DINOv2-B crop encoder takes 3.56 ms per crop (trtexec, FP16, batch 1) and 9.48 ms for three
crops at batch 3. Inside the pipeline, the paper's profiled passes measured the encoder stage at 9.2 to 13.1 ms per image with DINOv2-B
and 5.2 to 5.4 ms with DINOv2-S (`--passes profiled` gives the stage breakdown).

## 6. How the competing methods were timed

The competing methods ran under the same protocol, on the same lists, in T4 sessions of the same cloud. Their
exporters and harnesses were written against the authors' repositories and are not part of this repository. This
section describes them so that a port can be timed in the same way.

**TensorRT ports.** One ONNX graph per method (opset 17, fixed input), built with TensorRT 10.16 and verified against
the release. Pre- and post-processing are the release's own, in PyTorch.

| method | engine input | precision | engine | pre-processing | post-processing |
|---|---|---|---|---|---|
| WaterMask R-CNN (R101) | 512 x 512 (UIIS10K model), 1024 x 1024 (USIS10K and USIS16K models) | FP16 | the whole detector incl. RPN and box-head NMS, RoIAlign and the mask head on 100 detections | mmdet Resize (keep ratio) and Pad (value 114) of the release's test pipeline; its data pre-processor | rescaled boxes, masks pasted at the image size, threshold 0.5 |
| Clarity-Former (Swin-S) | 800 x 1088 | FP32 (the FP16 engine returns non-finite outputs) | backbone, heads and point NMS | ResizeShortestEdge (800, max 1333), pixel mean / std, /32 padding (zero-padded to the engine's size, or resized to fit) | the release's `inference_single_image`: score threshold, the dynamic mask head, matrix NMS, masks at the image size |
| DiveSeg (ViT-L) | 480 x 640 | FP16 | backbone and Mask2Former head | resize to 480 x 640 where needed, the release's Fourier style image, pixel mean / std, /32 padding | the release's instance inference: top 100, masks upsampled to the image size and thresholded at 0 |

**The shared harness around each port.**
- decode: the shared reader;
- method: upload, float conversion on the GPU (true division by 255, equal to `torchvision`'s `to_tensor` bit for bit),
  the port's pre-processing, engine and post-processing;
- the shared output step: `kernels.gpu_rle`, each mask's COCO run-length transitions computed on the GPU inside its
  bounding box and copied to the host;
- boxes, categories and scores copied to the host.

To time another method the same way, write a `step(path, clock)` that does this and returns `{"decode_s": ...}`, and
pass it to `protocol.time_images`.

**As released.** Supplementary Table S1 (c) also lists each method's own PyTorch pipeline as released, from the image
file to the same end point (masks, scores and categories in host memory; COCO encoding not timed):
- WaterMask: MMDetection's `inference_detector`;
- Clarity-Former: `cv2.imread`, ResizeShortestEdge and the release's inference;
- DiveSeg: the release's mapper and inference, with the USIS16K long side capped at 1,333 px.

These ran with the same lists, warm-up and statistics.

## 7. Reproducing Table 6

Each list runs the model of its own protocol. The released weights are in `weights/` (see the README); the commands
use the default `--weights-dir weights`. The first run of each configuration exports the ONNX files and builds the
engines into `--workdir` (a few minutes on a T4); later runs reuse them. The engines are rebuilt when the GPU,
TensorRT or the ONNX file changes.

```bash
L=data/uiis10k/test; P=uiis10k                 # the UIIS10K list; for USIS16K: L=data/usis16k/test; P=usis16k

# CoRef-DETR, FP32 detector engines
coref-detr-benchmark e2e --system coref --protocol $P --cpc --precision fp32 --split $L --out runs/coref_${P}_fp32.json
# FP16 detector engines
coref-detr-benchmark e2e --system coref --protocol $P --cpc --precision fp16 --split $L --out runs/coref_${P}_fp16.json
# + budgeted PBR
coref-detr-benchmark e2e --system coref --protocol $P --cpc --precision fp16 --pbr budgeted --split $L \
    --out runs/coref_${P}_budgeted.json
# + budgeted PBR + DINOv2-S (fit the probe once; the regime stays the paper's for the protocol)
coref-detr-benchmark fit-probe --encoder dinov2-s --data data/$P --out weights/CPC/cpc_${P}_probe_dinov2-s.npz
coref-detr-benchmark e2e --system coref --protocol $P --cpc --precision fp16 --pbr budgeted --encoder dinov2-s \
    --split $L --out runs/coref_${P}_budgeted_s.json
# CoRef-DETR-HR, FP32 and FP16
coref-detr-benchmark e2e --system coref_hr --protocol $P --cpc --precision fp32 --split $L --out runs/hr_${P}_fp32.json
coref-detr-benchmark e2e --system coref_hr --protocol $P --cpc --precision fp16 --split $L --out runs/hr_${P}_fp16.json
```

- **Defaults** are the paper's protocol: `--warmup 10 --n 200 --passes back_to_back`, the ResNet-50 anchor at the end.
- **Checks and extras.**
  - `--verify 12` first checks the GPU kernels against the reference path on 12 images.
  - `--passes back_to_back,buffered,profiled` adds the buffered pass and the stage breakdown.
  - `--predictions preds.json --eval` adds the operating point's mask AP on the whole split (Table 6's AP column).
- **USIS10K-A** (`--protocol usis10k`, one category) has no CPC; drop `--cpc`.
- **Table 6 values** (T4, ms, median / p90 of method):

| row | UIIS10K list | USIS16K list |
|---|---|---|
| CoRef-DETR (FP32) | 66.3 / 77.7 | 52.4 / 65.5 |
| CoRef-DETR (FP16) | 37.4 / 49.7 | 25.7 / 39.8 |
| + budgeted PBR | 28.1 / 36.0 | 24.9 / 46.0 |
| + budgeted PBR + DINOv2-S | 22.4 / 31.1 | 18.1 / 32.3 |
| CoRef-DETR-HR (FP32) | 99.1 / 113.0 | 90.0 / 102.8 |
| CoRef-DETR-HR (FP16) | 45.3 / 57.9 | 32.9 / 47.4 |

The shared JPEG decode took 2.6 to 4.0 ms (UIIS10K list) and 6.4 to 10.2 ms (USIS16K list) at the median.
Absolute latency on unlocked clocks varies between T4 sessions by up to about 12 % (Section 9); compare the ResNet-50
anchor of your session (6.4 to 7.2 ms in the sessions of Table 6).

Parameter counts are in each result file. GFLOPs are not computed by this package.

## 8. Output files

`e2e --out` writes one JSON file:

| key | content |
|---|---|
| `pipeline` | the files, system, backend, precision, PBR setting, CPC regime and encoder, kernels, engine files, parameters (M) |
| `builds` | TensorRT builds done by this run (time, size, TensorRT version) |
| `environment` | `coref-detr-benchmark env` |
| `latency` | `warmup`, `n`, `images` (the timed file names), `files_prewarmed`, and per pass `method` / `decode` / `total` (`median_ms`, `mean_ms`, `p90_ms`, `n`), `per_image_mean` (detections, PBR patches, megapixels, window megapixels), `throttle` (NVML: SM-clock range, throttle reasons, temperature, board power and energy over the pass, the monitored board), `energy_j_per_image`, and `stages` for the profiled pass |
| `anchor_resnet50_fp32` | the session anchor |
| `clock_lock` | whether clocks were locked |
| `verify`, `ap` | with `--verify` and `--eval` |

## 9. Repeating the measurements

**In another T4 session.** The commands of Section 7, with `--verify 12` and `--eval`, run in another cloud T4 session
(driver 580.178.04, TensorRT 10.16.1.11, PyTorch 2.11.0, unlocked clocks), gave the following method latency (median /
p90, ms) and mask AP of the operating point on the whole test split, next to Table 6:

| row | list | method | Table 6 | AP | Table 6 |
|---|---|---|---|---|---|
| CoRef-DETR (FP32) | UIIS10K | 70.3 / 85.9 | 66.3 / 77.7 | 49.90 | 49.91 |
| CoRef-DETR (FP16) | UIIS10K | 33.6 / 44.7 | 37.4 / 49.7 | 49.84 | 49.84 |
| CoRef-DETR-HR (FP16) | UIIS10K | 39.8 / 52.1 | 45.3 / 57.9 | 50.08 | 50.09 |
| CoRef-DETR (FP32) | USIS16K | 58.4 / 71.1 | 52.4 / 65.5 | 90.03 | 90.02 |
| CoRef-DETR (FP16) | USIS16K | 24.0 / 38.5 | 25.7 / 39.8 | 90.06 | 90.06 |

- Every row passed `--verify 12`: 600 of 600 masks bit-identical, the same groups and CPC records, Q and scores within
  2e-7.
- AP agrees within 0.015. The engines are built on the GPU at hand, and TensorRT's choice of kernels changes their
  rounding. On USIS16K, the twelve statistics of `--eval`, size strata included, equal those of the evaluation behind
  the paper's tables on the same predictions.
- The method latency differs from Table 6 by -12 % to +11 %, mostly with the SM clock, which the T4's 70 W power cap
  lowers under load (the result files record it under `throttle`). The FP32 rows ran at a median of 780 and 915 MHz in
  this session, against 990 and 1,095 MHz in the sessions of Table 6; the UIIS10K FP16 rows ran at 1,080 MHz, against
  1,020 and 975 MHz.
- JPEG decoding, which runs on the CPU outside "method", took 2.8 to 3.2 ms per UIIS10K image in most runs and
  10.5 ms in one (2.6 to 4.0 ms in the sessions of Table 6).

The DINOv2-S probe of the fastest operating point is not among the released weights; `fit-probe` fits it on the
training split (Section 7).
