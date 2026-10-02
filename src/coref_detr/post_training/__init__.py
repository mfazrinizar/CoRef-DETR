# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Post-training components: what CoRef-DETR adds to a trained detector without retraining it.

    soup.py            W    weight soup of the seeds' checkpoints
    proposals.py       P    diverse selection of the encoder proposals (applied inside the detector, eval mode)
    layer_average.py   L    class posteriors averaged over the last decoder layers
    pbr.py             PBR  posterior-conditioned boundary refiner, and fitting it
    quality.py         Q    mask-quality score on the refined logits
    cpc.py             CPC  crop-probe category refinement, fitting its probe, and its activation rule

Import the modules themselves (``from coref_detr.post_training import pbr``). The package imports nothing on its own:
the detector imports ``proposals`` from here.
"""
