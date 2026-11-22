# CoRef-DETR

> **For peer review only.** This repository is private. It is shared through this link only with the reviewers of the submitted manuscript, for the purpose of the review. Please do not share the link before the paper is accepted and published.

Code and weights for **CoRef-DETR: Decoupled Global Context and Selective Boundary-Category Refinement for Underwater
Instance Segmentation**.

CoRef-DETR is a compact detection transformer (DINOv2-S backbone, 33.4 M parameters) with
three stages:

1. **DGC detector.** Global self-attention on a 384-pixel token grid, while supervision and mask decoding stay in a
   576-pixel frame.
2. **PBR + Q.** A 47.7 k-parameter boundary refiner corrects the mask logits on predicted boundaries, and a quality score
   computed on the corrected masks re-ranks the detections.
3. **CPC.** A frozen DINOv2-B crop encoder and a linear probe revise the categories of at most three masks per image. A
   validation rule chooses between soft fusion and a confident-disagreement gate.

CoRef-DETR-HR uses the same stages on a detector that reads the full 576-pixel input.

## Architecture

![CoRef-DETR framework](docs/architecture.png)

*Fig. 2 of the paper: the framework of CoRef-DETR.* (a) Overview: the three stages and the output each changes (every
thumbnail shows the same masks, and orange outlines mark the masks that CPC reads). (b) The DGC detector: the
576-pixel image is resampled to 384 pixels (AA: antialiased), all twelve encoder blocks attend globally, a C2f
projector fuses four block outputs into the memory F, 100 selected proposals give the reference boxes of learned
content queries, and the decoder and mask head work in the 576-pixel frame. Purple: the post-training components
that act on the detector, W (weight soup of the three seed models), P (proposal selection), and L (layer averaging);
C: concatenation; red: training-only losses. (c) The boundary stage: the refiner of PBR corrects the mask logits in
32 x 32 patches on mask boundaries, averaged where patches overlap, and Q rescores every detection. (d) The category
stage: at most three distinct masks per image, those with the highest raw score, are encoded by a frozen DINOv2-B
and classified by a linear probe, and a rule evaluated once per protocol on validation objects selects soft fusion
or the disagreement gate.

## Install

Python 3.10 or later and PyTorch 2.1 or later (CUDA recommended).

```bash
pip install -e .            # torch, torchvision, numpy, pillow, pycocotools, scipy
pip install -e ".[dev]"     # adds pytest and ruff; run the tests with `pytest`
pip install -e ".[benchmark]"   # adds onnx, TensorRT 10 and Triton for the latency benchmark (see Latency)
```

## Code layout

```
src/coref_detr/
├── models/                 the detectors: baseline, coref (DGC), coref_hr; adapted from RF-DETR
├── post_training/          the post-training components of the paper
│   ├── soup.py             W    weight soup of the three seeds
│   ├── proposals.py        P    diverse encoder-proposal selection (inside the detector, eval mode)
│   ├── layer_average.py    L    category posteriors averaged over the last two decoder layers
│   ├── pbr.py              PBR  boundary refiner, and fitting it
│   ├── quality.py          Q    mask-quality score on the refined logits
│   └── cpc.py              CPC  crop-probe category refinement, its probe, and the activation rule
├── data/                   COCO-format datasets, size cap, and training augmentation
├── training/               training loop of one seed: parameter groups and schedule, weight EMA, validation
├── inference/              end-to-end predictor: the detector with the post-training components
├── evaluation/             COCO mask AP with the paper's conventions
├── benchmarks/             latency as in the paper: protocol, TensorRT pipeline, GPU kernels, coref-detr-benchmark
└── cli/                    the coref-detr-* commands, thin wrappers over the packages above
docs/benchmark.md           the latency methodology
tests/                      unit tests (pytest)
```

## Data

Each benchmark is a folder with one sub-folder per split. A split folder holds the images and a COCO file named
`_annotations.coco.json` (category ids 1..C; crowd annotations are ignored in training).

```
data/<protocol>/{train,valid,test}/_annotations.coco.json + images
```

| protocol | benchmark | categories | test images |
|---|---|---|---|
| `uiis` | UIIS ([Lian et al., ICCV 2023](https://doi.org/10.1109/ICCV51070.2023.00126)) | 7 | 691 |
| `uiis10k` | UIIS10K ([Li et al., 2025](https://arxiv.org/abs/2505.15581)) | 10 | 2,010 |
| `usis10k` | USIS10K, class-agnostic ([Lian et al., ICML 2024](https://arxiv.org/abs/2406.06039)) | 1 | 1,596 |
| `usis10k_multi` | USIS10K, seven-category | 7 | 1,596 |
| `usis16k` | USIS16K ([Hong et al., 2025](https://arxiv.org/abs/2506.19472)), released split (11,242 / 1,539 / 3,370 images) | 158 | 3,370 |

UIIS has no validation partition separate from its test partition, so its `valid` and `test` folders hold the same 691
images. Mask AP uses COCO size strata on every protocol except USIS16K, whose strata are fractions of the image area
(< 5 %, 5 to 30 %, > 30 %).

## Weights

Download the [Google Drive folder](https://drive.google.com/drive/folders/1XBbVQFfcf6mlf5epEsw1_Gk79t3Mjdpb?usp=sharing)
as `weights/`, keeping its sub-folders. Every file is a final trained model of the paper. `weights/SHA256SUMS` lists
their hashes; check them with `cd weights && sha256sum -c SHA256SUMS`.

| folder | file (per `<protocol>`) | content |
|---|---|---|
| `CoRef-DETR/` | `coref-detr_<protocol>_detector.pth` | DGC detector, soup of three seeds |
| | `coref-detr_<protocol>_pbr.pth` | boundary refiner fitted on that detector |
| `CoRef-DETR-HR/` | `coref-detr-hr_<protocol>_detector.pth` | 576-pixel detector, soup of three seeds |
| | `coref-detr-hr_<protocol>_pbr.pth` | boundary refiner fitted on that detector |
| `CPC/` | `cpc_<protocol>_probe.npz` | CPC linear probe, used by both systems (all protocols but `usis10k`) |
| `Baseline/` | `baseline_<protocol>_s{17,29,43}.pth` | base RF-DETR-Seg detector at 384 px, three seeds |
| `WaterMask/`, `Clarity-Former/`, `DiveSeg/` | see [Retrained competing methods](#retrained-competing-methods) | |

The DINOv2-B crop encoder (`facebook/dinov2-base`, Apache-2.0) is downloaded into `weights/` on first use.

Test mask AP (%) of the released weights:

| system | UIIS | UIIS10K | USIS10K-A | USIS10K-M | USIS16K |
|---|---|---|---|---|---|
| Baseline (mean of three seeds) | 35.13 | 46.04 | 68.04 | 49.47 | 85.72 |
| CoRef-DETR | 37.85 | 49.80 | 70.70 | 52.95 | 87.94 |
| CoRef-DETR + CPC | 38.05 | 49.92 | n/a | 53.40 | 90.03 |
| CoRef-DETR-HR | 38.35 | 49.94 | 71.57 | 52.43 | 88.18 |
| CoRef-DETR-HR + CPC | 38.52 | 50.01 | n/a | 52.82 | 90.41 |

## Run the released models

```bash
# CoRef-DETR + CPC on the USIS16K test split, written to preds.json and scored
coref-detr-predict --system coref --cpc --protocol usis16k --split data/usis16k/test --eval --out preds.json

# CoRef-DETR-HR without CPC on UIIS10K; a baseline seed
coref-detr-predict --system coref_hr --protocol uiis10k --split data/uiis10k/test --eval
coref-detr-predict --system baseline --seed 17 --protocol uiis10k --split data/uiis10k/test --eval

# your own images (COCO-style results with RLE masks)
coref-detr-predict --system coref --cpc --protocol uiis10k --images img1.jpg img2.jpg --out preds.json

# score any COCO results file
coref-detr-evaluate --ann data/usis16k/test/_annotations.coco.json --pred preds.json
```

From Python:

```python
from coref_detr import Predictor

p = Predictor("weights/CoRef-DETR/coref-detr_uiis10k_detector.pth", refiner="weights/CoRef-DETR/coref-detr_uiis10k_pbr.pth",
              probe="weights/CPC/cpc_uiis10k_probe.npz", protocol="uiis10k", device="cuda")
instances = p("image.jpg")   # dicts: category_id, score, bbox (xywh), segmentation (RLE)
```

## Latency

The paper times every method on one NVIDIA T4 with one protocol: batch 1, 10 warm-up images, then 200 test images
back to back, from the upload of the decoded image to the final masks, scores and categories in host memory.
CoRef-DETR runs as a TensorRT pipeline: two detector engines around proposal selection, GPU kernels for PBR, Q and the
mask output, and engines for the refiner and the crop encoder. `coref-detr-benchmark` repeats these measurements. It
needs a CUDA GPU, TensorRT 10 (the paper used 10.16.1.11) and, for the engine-only numbers, `trtexec`.
[docs/benchmark.md](docs/benchmark.md) gives the full methodology and the commands for every row of Table 6. Each
pass also records the GPU board energy per image (Supplementary Table S22).

```bash
pip install -e ".[benchmark]"

# end to end: CoRef-DETR + CPC with FP16 detector engines on the first 210 UIIS10K test images (Table 6)
coref-detr-benchmark e2e --system coref --protocol uiis10k --cpc --precision fp16 --split data/uiis10k/test \
    --out runs/latency_coref_uiis10k_fp16.json

# FP32 detector engines (the accuracy reported in the paper), checking the GPU kernels against the reference path first
coref-detr-benchmark e2e --system coref --protocol uiis10k --cpc --precision fp32 --split data/uiis10k/test --verify 12

# the detector alone with the paper's trtexec commands (FP16, median GPU compute time; 8.36 ms on the paper's T4)
coref-detr-benchmark trtexec --system coref --protocol uiis10k --workdir runs/trtexec
```

## Reproduce

All steps run per protocol. The commands use UIIS10K.

```bash
# 1. three seeds of a detector: --arch coref (DGC), coref_hr (576 px), or baseline (384 px).
#    Fine-tunes the COCO-pretrained RF-DETR-Seg Small checkpoint (downloaded on first use).
for s in 17 29 43; do
  coref-detr-train --data data/uiis10k --arch coref --seed $s --out runs/uiis10k_coref_s$s
done
# two GPUs: torchrun --nproc_per_node 2 -m coref_detr.cli.train ... --batch-size 4 --grad-accum 2

# 2. weight soup (W)
coref-detr-soup runs/uiis10k_coref_s{17,29,43}/checkpoint_best_total.pth \
    --out weights/CoRef-DETR/coref-detr_uiis10k_detector.pth

# 3. boundary refiner (PBR), fitted on the soup's predictions for 3,000 training images
coref-detr-fit-pbr --detector weights/CoRef-DETR/coref-detr_uiis10k_detector.pth --data data/uiis10k \
    --out weights/CoRef-DETR/coref-detr_uiis10k_pbr.pth

# 4. CPC probe on ground-truth crops of the training split, then the activation rule on validation data
coref-detr-fit-probe --data data/uiis10k --out weights/CPC/cpc_uiis10k_probe.npz
coref-detr-fit-probe --data data/uiis10k --rule --probe weights/CPC/cpc_uiis10k_probe.npz \
    --detector weights/CoRef-DETR/coref-detr_uiis10k_detector.pth --refiner weights/CoRef-DETR/coref-detr_uiis10k_pbr.pth

# 5. test predictions and mask AP
coref-detr-predict --system coref --cpc --protocol uiis10k --split data/uiis10k/test --eval
```

The training settings are the paper's:
- **Schedule.** 20 epochs, effective batch 16, AdamW with learning rate 1e-4 and weight decay 1e-4. The DINOv2
  encoder uses 1.5e-4 with layer decay 0.8 and component decay 0.7², the decoder 0.7 × 1e-4.
- **Learning rate.** A two-epoch warm-up, then cosine decay to 5 %.
- **Stabilisers.** Gradient clipping at 0.1, bf16 autocast, and an EMA of the weights.
- **Checkpoint selection.** Validation every 2 epochs (use `--eval-every 1` on USIS16K); the best of the live and the
  EMA weights is kept.

Augmentation follows Supplementary Table S3 of the paper. Mixed-precision training on GPUs is not bit-reproducible, so a
retrained model can differ slightly from the released weights. The activation rule chose soft fusion
on USIS16K and the gate on UIIS10K and USIS10K-M; UIIS takes the gate by default. `coref-detr-predict` uses these
regimes; `--regime` overrides them.

## Retrained competing methods

The paper retrains each competing method with the authors' code and configurations, with seeds 17, 29 and 43, on all
five protocols and on held-out UIIS (Supplementary Table S14). Where the authors released no model for a protocol,
Table 3 of the paper shows the seed-17 retraining; those checkpoints are in the method's folder. Run them with the authors'
repositories: [WaterMask R-CNN](https://github.com/LiamLian0727/WaterMask),
[Clarity-Former](https://github.com/FruitChr/Clarity-Former), and [DiveSeg](https://github.com/ettof/Diveseg).

| folder | files | seed-17 checkpoints in this folder (Table 3) | protocols with the authors' released model |
|---|---|---|---|
| `WaterMask/` | `watermask_r101_<protocol>.pth`: R101, 2× schedule (MMDetection format) | uiis10k, usis10k, usis10k_multi, usis16k | uiis |
| `Clarity-Former/` | `clarity-former_swin-s_<protocol>.pth`: Swin-S, 90k iterations (Detectron2 format) | uiis, uiis10k, usis10k, usis10k_multi | usis16k |
| `DiveSeg/` | `diveseg_vit-l_<protocol>.pth`: ViT-L, 30k iterations (Detectron2 format) | uiis10k, usis16k; uiis as a reproduction check | uiis, usis10k, usis10k_multi |

For the other protocols the paper uses the authors' own released weights, which are not redistributed here. The
`README.txt` in each folder lists the exact files and where the authors publish them.

## License

CoRef-DETR is released under the Apache License 2.0 (`LICENSE`), Copyright 2026 The CoRef-DETR Authors.

The detector code in `src/coref_detr/models/` and its ONNX export in `src/coref_detr/benchmarks/export.py` are adapted
from [RF-DETR](https://github.com/roboflow/rf-detr) (Apache-2.0), which builds on LW-DETR, Conditional DETR, DETR and
Deformable DETR. The DINOv2 modules are adapted from HuggingFace Transformers. Each adapted file keeps its original
notices.

`NOTICE` lists every adapted work with its copyright, its license and the files that use it. It also includes the
license texts of the three works not under Apache-2.0 (ConvNeXt, Deformable-Convolution-V2-PyTorch, torchvision).
