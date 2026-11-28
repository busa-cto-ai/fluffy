"""Resolve proposed withdrawals and restorations from the published READ tokens."""

import torch
from torch import nn
from torch.nn import functional as F

from .binding_reader import BindingHead


def result_log_probs(factors):
    """Columns are restore and approve logits. Agreement leaves the notice current."""
    yes, no = F.logsigmoid(factors), F.logsigmoid(-factors)
    current = torch.logaddexp(yes.sum(-1), no.sum(-1))
    withdrawn = torch.logaddexp(yes[..., 0] + no[..., 1], no[..., 0] + yes[..., 1])
    return torch.stack((current, withdrawn), -1)


class DecisionReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 1)
        self.queries = nn.Linear(width, 2, bias=False)
        self.readouts = nn.ModuleList(nn.Linear(width, 1) for _ in range(2))
        nn.init.zeros_(self.queries.weight)

    def forward(self, x, members):
        mask = members[:, :, None, :]
        scores = self.queries(x).transpose(1, 2)[:, None, :, :]
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = weights.softmax(-1).masked_fill(~mask, 0)
        pooled = weights @ x[:, None, :, :]
        factors = torch.cat(
            [head(pooled[:, :, i]) for i, head in enumerate(self.readouts)], dim=-1
        )
        uniform = members.to(x.dtype) / members.sum(-1, keepdim=True).clamp_min(1)
        return self.gate(uniform @ x), factors


class DecisionStatus(nn.Linear):
    """Keep the parent's ordinary-notice classifier and its checkpoint keys."""

    def forward(self, features):
        ordinary, gate, factors = features.split((self.in_features, 1, 2), dim=-1)
        fallback = super().forward(ordinary)
        decision = result_log_probs(factors)
        other = torch.full_like(gate, torch.finfo(gate.dtype).min)
        return torch.where(gate >= 0, torch.cat((other, decision), -1), fallback)


class DecisionBindingHead(BindingHead):
    def __init__(self, width):
        super().__init__(width, token_authority=True)
        self.status = DecisionStatus(width, 3)
        self.decision = DecisionReadout(width)

    def pool_authority(self, x, member):
        base = super().pool_authority(x, member)
        gate, factors = self.decision(x, member)
        return torch.cat((base, gate, factors), dim=-1)
