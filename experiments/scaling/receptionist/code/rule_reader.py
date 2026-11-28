"""Compare contextual sentence representations in the published evidence bank."""

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import DAYS, FIELDS
from .evidence import SpanPolicy, sentence_features


class RuleReader(SpanPolicy):
    def __init__(self, inputs, width=128):
        super().__init__(inputs, width, applicability=True)
        self.requires_grad_(False)
        self.rule_values = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.GELU()
        )
        self.pool = nn.Linear(width, 4)
        self.combine = nn.Linear(4 * width, width)
        self.compare = nn.TransformerEncoderLayer(
            width,
            4,
            2 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.rule_null = nn.Parameter(torch.zeros(1, 1, width))
        self.rule_key = nn.Linear(width, width)
        self.rule_query = nn.Sequential(
            nn.Linear(len(DAYS) + len(FIELDS), width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.status = nn.Linear(width, 1)

    def publish(self, x, g):
        base, left, right, members = self.project_bank(x, g)
        valid = members.any(-1)
        v = self.rule_values(x)
        scores = self.pool(v).transpose(1, 2)[:, None]
        attention = scores.masked_fill(~members[:, :, None], -1e4).softmax(-1)
        sentences = self.combine((attention @ v[:, None]).flatten(2))
        states = self.compare(
            torch.cat([self.rule_null.expand(len(x), -1, -1), sentences], dim=1),
            src_key_padding_mask=~F.pad(valid, (1, 0), value=True),
        )
        prior = self.superseded(sentence_features(x, members))
        status = self.status(states[:, 1:]) + 0.25 * prior
        # Keep the revision-status score with its sentence. The null is always available.
        keys = torch.cat(
            [base, self.rule_key(states), F.pad(status, (0, 0, 1, 0), value=-20.0)],
            dim=-1,
        )
        return keys, left, right, valid, g

    def forward(self, bank, day, field):
        keys, left, right, valid, groups = bank
        width = self.null.size(-1)
        sentence, start, end = super().forward(
            (keys[:, :, :width], left, right, valid, groups), day, field
        )
        q = self.rule_query(torch.cat((day, field), -1))
        correction = torch.einsum("bqd,bsd->bqs", q, keys[:, :, width:-1]) * self.scale
        score = sentence + correction + F.logsigmoid(-keys[:, None, :, -1])
        return (
            score.masked_fill(~F.pad(valid, (1, 0), value=True)[:, None], -1e4),
            start,
            end,
        )


class AlignedRuleReader(RuleReader):
    """Adapt sentence keys at publication from frozen contextual text vectors."""

    def __init__(self, inputs, width=128):
        super().__init__(inputs, width)
        self.requires_grad_(False)
        self.alignment = nn.Sequential(
            nn.LayerNorm(2 * inputs),
            nn.Linear(2 * inputs, width),
            nn.GELU(),
            nn.Linear(width, width + 1),
        )
        nn.init.zeros_(self.alignment[-1].weight)
        nn.init.zeros_(self.alignment[-1].bias)

    def publish(self, x, g):
        keys, left, right, valid, groups = super().publish(x, g)
        members = (
            g[:, None] == torch.arange(valid.size(1), device=g.device)[None, :, None]
        )
        delta = self.alignment(sentence_features(x, members))
        width = self.null.size(-1)
        correction = F.pad(delta, (width, 0, 1, 0))
        return keys + correction, left, right, valid, groups
