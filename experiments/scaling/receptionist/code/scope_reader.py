"""Locate a currently applicable directive from the contextual READ tokens."""

import torch
from torch import nn
from torch.nn import functional as F

from .operator_reader import OperatorHead
from .ordinary_fields import OrdinaryFieldReader


def sentence_means(x, g):
    member = (
        g[:, None, :] == torch.arange(int(g.max()) + 1, device=g.device)[None, :, None]
    )
    return (member.to(x.dtype) @ x) / member.sum(-1, keepdim=True).clamp_min(
        1
    ), member.any(-1)


def with_absence(head, means, valid):
    return F.pad(head(means).squeeze(-1).masked_fill(~valid, -1e4), (1, 0))


class ContextualOperator(OperatorHead):
    def __init__(self, inputs, kind):
        super().__init__(inputs, kind)
        self.scope = nn.Linear(inputs, 1)

    def forward(self, x, g, *, sentence=None):
        loc = with_absence(self.scope, *sentence_means(x, g))
        selected = loc.argmax(-1) - 1 if sentence is None else sentence
        _, attention, decision, factors = super().forward(x, g, sentence=selected)
        return loc, attention, decision, factors


class ScopedReader(OrdinaryFieldReader):
    def __init__(self, inputs, kind):
        super().__init__(inputs, kind)
        self.operator = ContextualOperator(inputs, kind)
        self.requires_grad_(False)
        self.operator.scope.requires_grad_(True)
