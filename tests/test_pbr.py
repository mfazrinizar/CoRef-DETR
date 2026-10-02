# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
import numpy as np
import torch

from coref_detr.post_training import pbr


def test_refiner_starts_as_identity():
    net = pbr.BoundaryRefiner().eval()
    rgb, logit = torch.randn(4, 3, 32, 32), torch.randn(4, 1, 32, 32) * 4
    assert torch.equal(net(rgb, logit), logit)
    assert sum(p.numel() for p in net.parameters()) == 47745


def test_refine_with_identity_net_keeps_logits():
    net = pbr.BoundaryRefiner().eval()
    Z = torch.full((2, 70, 90), -5.0)
    Z[:, 20:50, 30:60] = 5.0
    img = torch.zeros(3, 70, 90)
    assert torch.allclose(pbr.refine(Z, img, net), Z)


def test_erode3_counts_border_as_foreground():
    m = np.ones((5, 6), np.uint8)
    assert pbr.erode3(m).all()
    m[2, 3] = 0
    er = pbr.erode3(m)
    assert er[1:4, 2:5].sum() == 0 and er.sum() == 30 - 9

