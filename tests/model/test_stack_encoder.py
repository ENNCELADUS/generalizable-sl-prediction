"""Stack-Large's embedding path as a module that trains (src/model/stack_encoder.py),
on a small model with Stack's two calls. No test needs Stack's weights."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.model.stack_encoder import StackEncoder


class TinyStack(nn.Module):
    """Stack's two calls in shape, with one ``qkv`` and one ``proj`` layer; a cell's
    embedding reads the mean of its set."""

    def __init__(self) -> None:
        super().__init__()
        self.gene_reduction = nn.Linear(5, 6)
        self.qkv = nn.Linear(6, 6, bias=False)
        self.proj = nn.Linear(6, 6)
        self.output_mlp = nn.Linear(6, 5)

    def _reduce_and_tokenize(self, features):
        sets, cells, _ = features.shape
        return self.gene_reduction(features).reshape(sets, cells, 3, 2)

    def _run_attention_layers(self, tokens):
        x = self.proj(self.qkv(tokens.reshape(*tokens.shape[:2], -1)))
        return (x + x.mean(dim=1, keepdim=True)).reshape(tokens.shape)


def test_the_untrained_lora_is_the_pretrained_encoder_and_only_it_trains():
    torch.manual_seed(0)
    counts = torch.poisson(torch.full((2, 7, 5), 3.0))
    stack = TinyStack()
    pretrained = StackEncoder(TinyStack(), "full", None)
    pretrained.model.load_state_dict(
        {k: v for k, v in stack.state_dict().items() if "output_mlp" not in k}
    )
    encoder = StackEncoder(stack, "lora", 2)
    assert not hasattr(encoder.model, "output_mlp")
    out = encoder(counts)
    assert out.shape == (2, 7, 6)
    assert torch.allclose(out, pretrained(counts), atol=1e-6)
    names = {n for n, p in encoder.named_parameters()
             if any(p is q for q in encoder.trained)}  # fmt: skip
    assert names and all("lora_" in n for n in names)
    assert {n.split(".")[1] for n in names} == {"qkv", "proj"}
    out.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.trained)


def test_full_trains_every_weight_and_an_unknown_form_is_refused():
    encoder = StackEncoder(TinyStack(), "full", None)
    assert len(encoder.trained) == len(list(encoder.parameters())) == 5
    with pytest.raises(ValueError, match="encoder.train"):
        StackEncoder(TinyStack(), "adapter", None)
