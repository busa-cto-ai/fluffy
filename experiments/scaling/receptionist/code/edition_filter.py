"""Use a calibrated publication-time edition logit after ranking complete sentences."""

import torch

from .fact_ranker import FactRanker


class EditionFilteredRanker(FactRanker):
    def __init__(self, inputs, threshold):
        super().__init__(inputs)
        self.threshold = threshold

    def forward(self, bank, day, field):
        scores, left, right = super().forward(bank, day, field)
        obsolete = bank[0][:, 1:, -1] > self.threshold
        written = scores[:, :, 1:].masked_fill(obsolete[:, None], -torch.inf)
        return torch.cat((scores[:, :, :1], written), dim=-1), left, right
