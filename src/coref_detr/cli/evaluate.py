# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Mask AP of COCO results: coref-detr-evaluate --ann data/usis16k/test/_annotations.coco.json --pred preds.json
(--area usis for USIS16K's size strata by fraction of the image area)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from coref_detr.evaluation import evaluate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--area", choices=("coco", "usis"), default=None)
    a = ap.parse_args()
    area = a.area or ("usis" if "usis16k" in a.ann else "coco")
    print(json.dumps({k: round(v, 2) for k, v in evaluate(a.ann, a.pred, area).items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
