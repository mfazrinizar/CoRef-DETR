# ------------------------------------------------------------------------
# CoRef-DETR
# Copyright (c) 2026 The CoRef-DETR Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
import numpy as np

from coref_detr.post_training import cpc


def _recs():
    seg = lambda c: {"size": [4, 4], "counts": c}  # noqa: E731
    return [{"image_id": 0, "category": 1, "segmentation": seg("a"), "score": 0.6, "q": 0.9},
            {"image_id": 0, "category": 2, "segmentation": seg("a"), "score": 0.2, "q": 0.9},
            {"image_id": 0, "category": 0, "segmentation": seg("b"), "score": 0.5, "q": 0.8}]


def test_posterior_is_a_distribution():
    pr = {"W": np.random.randn(6, 3), "b": np.zeros(3), "mu": np.zeros(6), "sd": np.ones(6)}
    p = cpc.posterior(pr, np.random.randn(5, 6).astype(np.float16))
    assert np.allclose(p.sum(1), 1.0)


def test_gate_fires_only_on_confident_disagreement():
    recs = _recs()
    _, _, index = cpc.unique_masks(recs)
    A = cpc._arrays(recs, index)
    P = np.asarray([[0.05, 0.05, 0.9], [0.5, 0.3, 0.2]], np.float32)   # mask a: probe says 2 (head 1); mask b agrees
    out = cpc.gate(recs, A, P)
    s = [r["score"] for r in out]
    assert np.isclose(s[0], 0.6 * 0.5 * 0.9)          # head hypothesis kept as a hedge
    assert np.isclose(s[1], 0.6 * 0.9)                # probe class takes the mask's top raw score
    assert np.isclose(s[2], 0.5 * 0.8)                # agreement: Full score
    assert len(out) == 3


def test_soft_fusion_adds_the_probe_class():
    recs = _recs()
    _, _, index = cpc.unique_masks(recs)
    A = cpc._arrays(recs, index)
    P = np.asarray([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], np.float32)
    out = cpc.soft_fusion(recs, A, P)
    assert np.isclose(out[0]["score"], 0.6 ** 0.5 * 0.2 ** 0.5 * 0.9)
    added = out[3:]
    assert {(r["segmentation"]["counts"], r["category"]) for r in added} == {("a", 0), ("b", 2)}
