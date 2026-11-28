"""Read edition status once per passage and add its learned margin to written ranks."""

import torch
from torch import nn

from .fact_ranker import FactRanker


class EditionMarginRanker(FactRanker):
    def __init__(self, inputs, scale):
        super().__init__(inputs)
        self.requires_grad_(False)
        self.edition_direction = nn.Linear(inputs, 1, bias=False)
        self.scale_margin = scale

    @staticmethod
    def means(x, groups, count):
        members = (
            groups[:, None, :] == torch.arange(count, device=x.device)[None, :, None]
        )
        return (members.to(x.dtype) @ x) / members.sum(-1, keepdim=True).clamp_min(1)

    def publish(self, x, g):
        keys, left, right, valid, groups = super().publish(x, g)
        margin = self.edition_direction(self.means(x, g, valid.size(1))).squeeze(-1)
        return keys, left, right, valid, margin, groups

    @staticmethod
    def adjust(scores, valid, margin, scale):
        if scale == 0:
            return scores
        written = scores[:, :, 1:].masked_fill(~valid[:, None], float("-inf"))
        adjusted = written + scale * margin[:, None]
        # Preserve the old null decision by preserving the best written score.
        ranked = written.amax(-1, keepdim=True) + (
            adjusted - adjusted.amax(-1, keepdim=True)
        )
        return torch.cat(
            (scores[:, :, :1], ranked.masked_fill(~valid[:, None], -1e4)), -1
        )

    def forward(self, bank, day, field):
        keys, left, right, valid, margin, g = bank
        scores, start, end = super().forward((keys, left, right, valid, g), day, field)
        return self.adjust(scores, valid, margin, self.scale_margin), start, end
