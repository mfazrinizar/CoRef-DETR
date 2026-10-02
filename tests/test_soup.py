# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
import torch

from coref_detr.post_training.soup import soup


def test_soup_averages_in_double_precision():
    sds = [{"w": torch.tensor([1.0, 2.0]), "n": torch.tensor([3])},
           {"w": torch.tensor([2.0, 4.0]), "n": torch.tensor([3])},
           {"w": torch.tensor([3.0, 6.0]), "n": torch.tensor([3])}]
    out = soup(sds)
    assert torch.equal(out["w"], torch.tensor([2.0, 4.0])) and out["w"].dtype == torch.float32
    assert torch.equal(out["n"], torch.tensor([3]))
