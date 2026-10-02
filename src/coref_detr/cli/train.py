# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Train one seed of a detector (baseline, coref = the DGC detector, coref_hr = the 576-pixel detector).

The paper's settings: fine-tune the COCO-pretrained RF-DETR-Seg Small checkpoint for 20 epochs; effective batch 16;
AdamW (learning rate 1e-4, weight decay 1e-4; the ViT encoder 1.5e-4 with layer decay 0.8 and component decay 0.7^2,
the decoder 0.7 x); two-epoch linear warm-up, then cosine decay to 5 % of the peak; gradient-norm clipping at 0.1;
bf16 autocast; an exponential moving average of the weights (decay 0.993, warm-up tau 100); validation mask AP every
2 epochs (every epoch with --eval-every 1, as on USIS16K) for the live and the averaged weights, and the better of the
two best checkpoints is kept as checkpoint_best_total.pth.

Single GPU:  coref-detr-train --data data/uiis10k --arch coref --seed 17 --out runs/uiis10k_coref_s17
Two GPUs:    torchrun --nproc_per_node 2 -m coref_detr.cli.train ... --batch-size 4 --grad-accum 2
"""
from __future__ import annotations

import argparse

from coref_detr.models import ARCHS
from coref_detr.training import TrainConfig, train


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset root with train/ and valid/ (COCO format)")
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4, help="per GPU")
    ap.add_argument("--grad-accum", type=int, default=0, help="0: reach an effective batch of 16")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pretrained", default="weights/rf-detr-seg-small.pt")
    ap.add_argument("--no-bf16", action="store_true")
    a = ap.parse_args()
    train(TrainConfig(data=a.data, arch=a.arch, out=a.out, seed=a.seed, epochs=a.epochs, batch_size=a.batch_size,
                      grad_accum=a.grad_accum, eval_every=a.eval_every, workers=a.workers, pretrained=a.pretrained,
                      bf16=not a.no_bf16))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
