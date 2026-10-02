import torch

from coref_detr.post_training.proposals import TAU, select_diverse_proposals


def test_suppresses_near_duplicates_and_keeps_topk():
    boxes = torch.tensor([[[0.30, 0.30, 0.20, 0.20], [0.301, 0.30, 0.20, 0.20], [0.70, 0.70, 0.20, 0.20],
                           [0.50, 0.20, 0.10, 0.10], [0.20, 0.80, 0.10, 0.10], [0.80, 0.20, 0.10, 0.10]]])
    scores = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]])
    valid = torch.ones(1, 6, dtype=torch.bool)
    assert select_diverse_proposals(scores, boxes, valid, 3, TAU).tolist() == [[0, 2, 3]]
    valid[0, 0] = False                                    # an invalid proposal is never chosen
    assert select_diverse_proposals(scores, boxes, valid, 3, TAU).tolist() == [[1, 2, 3]]


def test_fills_in_native_order_when_too_few_survive():
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]] * 4])     # identical boxes: one survivor
    scores = torch.tensor([[0.4, 0.9, 0.1, 0.6]])
    valid = torch.ones(1, 4, dtype=torch.bool)
    assert select_diverse_proposals(scores, boxes, valid, 3, TAU).tolist() == [[1, 3, 0]]
