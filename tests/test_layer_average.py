import torch

from coref_detr.post_training.layer_average import average_last_layers


def _out(layers):
    return {"pred_logits": layers[-1], "aux_outputs": [{"pred_logits": t} for t in layers[:-1]]}


def test_averages_the_posteriors_of_the_last_two_layers():
    torch.manual_seed(0)
    layers = [torch.randn(1, 5, 3) for _ in range(4)]
    p = (layers[-1].sigmoid() + layers[-2].sigmoid()) / 2
    assert torch.allclose(average_last_layers(_out(layers)), torch.logit(p), atol=1e-5)


def test_one_layer_returns_the_final_logits():
    torch.manual_seed(0)
    layers = [torch.randn(1, 5, 3) for _ in range(4)]
    assert torch.allclose(average_last_layers(_out(layers), last=1), layers[-1], atol=1e-4)
