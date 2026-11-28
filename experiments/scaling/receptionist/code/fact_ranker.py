"""Rerank written evidence while preserving the frozen reader's support decision."""

import torch
from torch import nn

from .corpus import DAYS, FIELDS
from .evidence import sentence_features
from .rule_reader import RuleReader


class FactRanker(RuleReader):
    def __init__(self, inputs, width=128):
        super().__init__(inputs, width)
        self.requires_grad_(False)
        self.rank_facts = nn.Sequential(
            nn.LayerNorm(5 * width + 1),
            nn.Linear(5 * width + 1, width),
            nn.GELU(),
            nn.Linear(width, len(DAYS) * len(FIELDS)),
        )
        nn.init.zeros_(self.rank_facts[-1].weight)
        nn.init.zeros_(self.rank_facts[-1].bias)

    @staticmethod
    def features(bank):
        keys, token, _, valid, g = bank
        members = (
            g[:, None] == torch.arange(valid.size(1), device=g.device)[None, :, None]
        )
        first_mean = sentence_features(token, members)
        last = (members * torch.arange(g.size(1), device=g.device)).amax(-1)
        last_token = token.gather(1, last[:, :, None].expand(-1, -1, token.size(-1)))
        return torch.cat([keys[:, 1:], first_mean, last_token], -1)

    def rescore(self, scores, features, valid, joint):
        delta = joint @ self.rank_facts(features).transpose(1, 2)
        ranked = (scores[:, :, 1:] + delta).masked_fill(~valid[:, None], float("-inf"))
        # The best written candidate keeps precisely the old best-written score.
        peak = ranked.amax(-1, keepdim=True)
        base_peak = (
            scores[:, :, 1:]
            .masked_fill(~valid[:, None], float("-inf"))
            .amax(-1, keepdim=True)
        )
        written = base_peak + (ranked - peak)
        return torch.cat(
            [scores[:, :, :1], written.masked_fill(~valid[:, None], -1e4)], -1
        )

    def forward(self, bank, day, field):
        baseline, start, end = super().forward(bank, day, field)
        joint = (day.unsqueeze(-1) * field.unsqueeze(-2)).flatten(-2)
        return self.rescore(baseline, self.features(bank), bank[3], joint), start, end
