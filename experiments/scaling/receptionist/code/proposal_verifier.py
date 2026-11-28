"""Judge the frozen reader's best written span using the request and the published READ."""

import torch
from torch import nn

from .corpus import DAYS, FIELDS
from .fact_ranker import FactRanker


def gather_rows(x, index):
    return x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def proposal(bank, scores, left, right):
    keys, l_tokens, r_tokens, valid, groups = bank
    written = scores[:, :, 1:].masked_fill(~valid[:, None], -torch.inf)
    peak, winner = written.max(-1)
    indices = torch.arange(valid.size(1), device=valid.device)
    others = written.masked_fill(indices == winner.unsqueeze(-1), -torch.inf)
    second, runner = others.max(-1)
    has_second = torch.isfinite(second)
    runner = torch.where(has_second, runner, winner)
    gap = torch.where(has_second, peak - second, 0.0)
    members = groups[:, None] == winner.unsqueeze(-1)
    start_scores = left.masked_fill(~members, -torch.inf)
    start = start_scores.argmax(-1)
    pos = torch.arange(groups.size(1), device=groups.device)
    ends = members & (pos >= start.unsqueeze(-1)) & (pos <= start.unsqueeze(-1) + 9)
    end_scores = right.masked_fill(~ends, -torch.inf)
    end = end_scores.argmax(-1)
    confidence = torch.stack(
        [
            (peak - scores[:, :, 0]).asinh(),
            gap.asinh(),
            start_scores.log_softmax(-1).amax(-1),
            end_scores.log_softmax(-1).amax(-1),
        ],
        -1,
    )
    features = torch.cat(
        [
            confidence,
            gather_rows(FactRanker.features(bank), winner),
            gather_rows(keys[:, 1:], winner) - gather_rows(keys[:, 1:], runner),
            gather_rows(l_tokens, start),
            gather_rows(r_tokens, end),
        ],
        -1,
    )
    return features, winner, start, end


class ProposalVerifier(FactRanker):
    def __init__(self, inputs, variant, threshold=0.0, width=128):
        super().__init__(inputs, width)
        self.requires_grad_(False)
        if variant not in ("confidence", "span"):
            raise ValueError("Unknown verifier")
        self.variant = variant
        self.threshold = float(threshold)
        self.body_norm = nn.LayerNorm(9 * width + 2, elementwise_affine=False)
        size = 4 if variant == "confidence" else 4 + 9 * width + 2
        self.verifier = nn.Sequential(
            nn.Linear(size, 96), nn.GELU(), nn.Linear(96, len(DAYS) * len(FIELDS))
        )
        nn.init.zeros_(self.verifier[-1].weight)
        nn.init.zeros_(self.verifier[-1].bias)

    def acceptance(self, features, joint):
        values = features[..., :4]
        if self.variant == "span":
            values = torch.cat([values, self.body_norm(features[..., 4:])], -1)
        return features[..., 0] + (self.verifier(values) * joint).sum(-1)

    def forward(self, bank, day, field):
        scores, left, right = super().forward(bank, day, field)
        features, *_ = proposal(bank, scores, left, right)
        joint = (day.unsqueeze(-1) * field.unsqueeze(-2)).flatten(-2)
        margin = self.acceptance(features, joint) - self.threshold
        written = scores[:, :, 1:]
        return (
            torch.cat(
                [written.amax(-1, keepdim=True) - margin.unsqueeze(-1), written], -1
            ),
            left,
            right,
        )
