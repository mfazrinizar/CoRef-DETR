# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
import pytest
import torch

from coref_detr.models import ARCHS, build_criterion, build_detector

PARAMS = {"baseline": 33.42, "coref": 33.42, "coref_hr": 33.91}     # millions, 10 categories, all 13 query groups


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_forward_shapes(arch):
    torch.manual_seed(0)
    model = build_detector(arch, num_classes=10).eval()
    assert abs(sum(p.numel() for p in model.parameters()) / 1e6 - PARAMS[arch]) < 0.01
    frame = ARCHS[arch]["frame"]
    with torch.no_grad():
        out = model(torch.randn(1, 3, frame, frame))
    assert out["pred_logits"].shape == (1, 100, 11)
    assert out["pred_boxes"].shape == (1, 100, 4)
    assert out["pred_masks"].shape == (1, 100, frame // 4, frame // 4)
    assert len(out["aux_outputs"]) == 3


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_export_path_equals_eager_forward(arch):
    """LWDETR.forward_export (no padding mask, last decoder layer only) returns the eager forward's last-layer outputs."""
    torch.manual_seed(0)
    model = build_detector(arch, num_classes=10).eval()
    with torch.no_grad():
        for p in model.parameters():                     # non-trivial heads (the box head's last layer starts at zero)
            p.normal_(0.0, 0.02)
        frame = ARCHS[arch]["frame"]
        x = torch.randn(1, 3, frame, frame)
        out = model(x)
        boxes, logits, masks = model.forward_export(x)
    assert torch.equal(boxes, out["pred_boxes"])
    assert torch.equal(logits, out["pred_logits"])
    assert torch.equal(masks, out["pred_masks"])


def test_crop_encoder_attention_scale_is_a_constant():
    from coref_detr.models.dinov2 import Dinov2Encoder, SelfAttention
    torch.manual_seed(0)
    enc = Dinov2Encoder("small").eval()
    attn = [m for m in enc.modules() if isinstance(m, SelfAttention)]
    assert {m.scale for m in attn} == {(384 // 6) ** -0.5}
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        h = enc(x)
        for m in attn:
            m.scale = None
        assert torch.equal(h, enc(x))


def test_criterion_runs():
    torch.manual_seed(0)
    model = build_detector("baseline", num_classes=3).train()
    crit = build_criterion(3)
    frame = ARCHS["baseline"]["frame"]
    masks = torch.zeros(1, frame, frame, dtype=torch.bool)
    masks[0, 100:200, 120:260] = True
    tgt = [{"labels": torch.tensor([1]), "boxes": torch.tensor([[190 / frame, 150 / frame, 140 / frame, 100 / frame]]),
            "masks": masks}]
    losses = crit(model(torch.randn(1, 3, frame, frame)), tgt)
    total = sum(losses[k] * crit.weight_dict[k] for k in losses if k in crit.weight_dict)
    assert torch.isfinite(total)
    total.backward()
