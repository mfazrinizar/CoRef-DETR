import torch

from coref_detr.post_training.quality import quality


def test_quality_of_a_confident_mask_is_one():
    Z = torch.full((1, 40, 40), -30.0)
    Z[0, 10:30, 10:30] = 30.0
    assert abs(float(quality(Z)[0]) - 1.0) < 1e-6


def test_quality_drops_with_uncertain_pixels():
    Z = torch.full((1, 40, 40), -30.0)
    Z[0, 10:30, 10:30] = 30.0
    Z[0, 30:34, 10:30] = 0.0                               # a band at p = 0.5 just outside the mask
    assert float(quality(Z)[0]) < 1.0
