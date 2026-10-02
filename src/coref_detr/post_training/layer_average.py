# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Layer averaging (L): the class posteriors of the last decoder layers, averaged and returned as logits."""
from __future__ import annotations

import torch

LAST_LAYERS = 2


def average_last_layers(out: dict, last: int = LAST_LAYERS) -> torch.Tensor:
    """The mean of sigmoid(class logits) over the last ``last`` decoder layers (the final layer and the preceding
    ``aux_outputs``), clamped to [1e-6, 1 - 1e-6] and returned as logits. ``out``: the detector's output dict."""
    aux = out["aux_outputs"]
    layers = [a["pred_logits"] for a in aux[len(aux) - (last - 1):]] if last > 1 else []
    layers.append(out["pred_logits"])
    pr = torch.stack([v.sigmoid() for v in layers]).mean(0).clamp(1e-6, 1 - 1e-6)
    return torch.log(pr / (1 - pr))
