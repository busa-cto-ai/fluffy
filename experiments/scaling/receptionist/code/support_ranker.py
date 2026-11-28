"""Learn whether the selected handbook supports the spoken request."""

import torch
from torch import nn

from .corpus import DAYS, FIELDS
from .fact_ranker import FactRanker


class SupportRanker(FactRanker):
    """Shift only the null score after ranking the available evidence sentences."""

    def __init__(self, inputs, width=128):
        super().__init__(inputs, width)
        self.requires_grad_(False)
        self.support = nn.Sequential(
            nn.LayerNorm(2 * (5 * width + 1)),
            nn.Linear(2 * (5 * width + 1), 96),
            nn.GELU(),
            nn.Linear(96, len(DAYS) * len(FIELDS)),
        )
        nn.init.zeros_(self.support[-1].weight)
        nn.init.zeros_(self.support[-1].bias)

    @staticmethod
    def support_context(bank, scores):
        features = FactRanker.features(bank)
        valid = bank[3]
        weights = scores[:, :, 1:].masked_fill(~valid[:, None], -1e4).softmax(-1)
        weighted = weights @ features
        average = (features * valid[:, :, None]).sum(1) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        return torch.cat((weighted, average[:, None].expand_as(weighted)), -1)

    def forward(self, bank, day, field):
        scores, left, right = super().forward(bank, day, field)
        joint = (day.unsqueeze(-1) * field.unsqueeze(-2)).flatten(-2)
        adjustment = (self.support(self.support_context(bank, scores)) * joint).sum(
            -1, keepdim=True
        )
        return (
            torch.cat((scores[:, :, :1] - adjustment, scores[:, :, 1:]), -1),
            left,
            right,
        )
