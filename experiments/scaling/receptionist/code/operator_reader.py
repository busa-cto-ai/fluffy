"""Read modifier and verb from contextual tokens before publishing the evidence bank."""

import torch
from torch import nn
from torch.nn import functional as F

from .inheritance_reader import InheritanceReader


class OperatorHead(nn.Module):
    def __init__(self, inputs, kind):
        super().__init__()
        if kind not in ("direct", "factored"):
            raise ValueError("Unknown operator objective")
        self.kind = kind
        self.project = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, 64), nn.GELU()
        )
        self.locate = nn.Linear(64, 1)
        self.attention = nn.Linear(64, 2)
        self.direct = (
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2))
            if kind == "direct"
            else None
        )
        self.factors = (
            nn.ModuleList(nn.Linear(64, 2) for _ in range(2))
            if kind == "factored"
            else None
        )

    def forward(self, x, g, *, sentence=None):
        z = self.project(x)
        membership = (
            torch.arange(int(g.max()) + 1, device=g.device)[None, :, None]
            == g[:, None, :]
        )
        valid = membership.any(-1)
        means = (
            membership.to(z.dtype) @ z / membership.sum(-1, keepdim=True).clamp_min(1)
        )
        loc = F.pad(self.locate(means).squeeze(-1).masked_fill(~valid, -1e4), (1, 0))
        scope = loc.argmax(-1) - 1 if sentence is None else sentence
        local = (g == scope[:, None]) & (g >= 0)
        attention = self.attention(z).transpose(1, 2).masked_fill(~local[:, None], -1e4)
        factors = attention.softmax(-1) @ z
        if self.kind == "direct":
            return loc, attention, self.direct(factors.flatten(1)), None
        logits = torch.stack(
            [head(factors[:, i]) for i, head in enumerate(self.factors)], 1
        )
        # Negating a suppressive verb permits using the ordinary value.
        logp = logits.log_softmax(-1)
        allow = torch.logsumexp(logp[:, 0] + logp[:, 1], -1)
        deny = torch.logsumexp(logp[:, 0] + logp[:, 1].flip([-1]), -1)
        return loc, attention, torch.stack((deny, allow), -1), logits


class OperatorReader(InheritanceReader):
    def __init__(self, inputs, kind):
        super().__init__(inputs)
        self.requires_grad_(False)
        self.operator = OperatorHead(inputs, kind)

    def publish(self, x, g):
        feat, valid, old, left, right = self.context(x, g)
        directive, permission, anchors, pointers, residual = self.policy(feat, valid)
        loc, _, new_permission, _ = self.operator(x, g)
        active = loc.argmax(-1, keepdim=True) > 0
        parts = (
            torch.where(active, loc, directive),
            torch.where(active, new_permission, permission),
            anchors,
            pointers,
            residual,
        )
        resolved = self.policy.resolve(parts, old)
        return resolved.transpose(1, 2), left, right, valid, g
