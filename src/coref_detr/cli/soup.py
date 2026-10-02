# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Weight soup (W): average the seeds' best checkpoints in double precision.

coref-detr-soup runs/uiis10k_coref_s{17,29,43}/checkpoint_best_total.pth --out weights/CoRef-DETR/coref-detr_uiis10k_detector.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from coref_detr.post_training.soup import soup, state_dict_of


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.checkpoints]
    meta = {k: v for k, v in cks[0].items() if k in ("arch", "num_classes", "categories", "protocol")}
    out = {"model": soup([state_dict_of(c) for c in cks]), **meta, "ingredients": [Path(p).name for p in a.checkpoints]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"soup of {len(cks)} checkpoints -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
