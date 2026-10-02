import math

import torch

from coref_detr.training import EMA, lr_factor


def test_schedule_warms_up_then_decays_to_five_percent():
    assert lr_factor(0, 1000) == 0.0
    assert abs(lr_factor(100, 1000) - 1.0) < 1e-12
    assert abs(lr_factor(1000, 1000) - 0.05) < 1e-12


def test_ema_copies_first_then_averages():
    m = torch.nn.Linear(2, 1)
    ema = EMA(m)
    with torch.no_grad():
        m.weight.fill_(1.0)
    ema.update(m)
    assert torch.equal(ema.module.weight, m.weight)
    with torch.no_grad():
        m.weight.fill_(3.0)
    ema.update(m)
    d = 0.993 * (1 - math.exp(-2 / 100))
    assert torch.allclose(ema.module.weight, torch.full_like(m.weight, d * 1.0 + (1 - d) * 3.0))
