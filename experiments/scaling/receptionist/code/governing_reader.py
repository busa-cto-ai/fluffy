"""Select a weekday rule once, then look for each requested field within its scope."""

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import DAYS, FIELDS
from .evidence import SpanPolicy, sentence_features


class GoverningHead(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.embed = nn.Sequential(
            nn.LayerNorm(2 * inputs), nn.Linear(2 * inputs, width), nn.GELU()
        )
        self.scope = nn.Linear(width, len(DAYS))
        self.owner_query = nn.Linear(width, width)
        self.owner_key = nn.Linear(width, width)
        self.distance = nn.Embedding(33, 1)
        nn.init.zeros_(self.distance.weight)
        self.field = nn.Linear(width, len(FIELDS))
        self.scale = width**-0.5

    def decisions(self, sentences, valid):
        h = self.embed(sentences)
        scope = self.scope(h).transpose(1, 2)
        pos = torch.arange(h.size(1), device=h.device)
        distance = self.distance(
            (pos[:, None] - pos[None]).clamp(-16, 16) + 16
        ).squeeze(-1)
        owner = (
            self.owner_query(h) @ self.owner_key(h).transpose(1, 2)
        ) * self.scale + distance

        def with_null(scores):
            return F.pad(scores.masked_fill(~valid[:, None], -1e4), (1, 0), value=0.0)

        return with_null(scope), with_null(owner), self.field(h)

    @staticmethod
    def answer(parts, valid, *, hard):
        scope, owner, field = parts
        if hard:
            chosen = scope.argmax(-1)
            in_scope = (chosen[:, :, None] == owner.argmax(-1)[:, None, :]) & (
                chosen[:, :, None] != 0
            )
            written = field.transpose(1, 2)[:, None].expand(-1, len(DAYS), -1, -1)
            scores = written.masked_fill(~in_scope[:, :, None, :], -1e4)
        else:
            # Sum over non-null latent headings shared by the day and candidate sentence.
            together = scope.softmax(-1)[:, :, 1:] @ owner.softmax(-1)[
                :, :, 1:
            ].transpose(1, 2)
            evidence = (
                together[:, :, None, :] * field.sigmoid().transpose(1, 2)[:, None]
            )
            scores = torch.logit(evidence, eps=1e-6)
        scores = scores.masked_fill(~valid[:, None, None, :], -1e4)
        return F.pad(scores.flatten(1, 2), (1, 0), value=0.0)


class GoverningReader(SpanPolicy):
    def __init__(self, inputs):
        super().__init__(inputs, applicability=True)
        self.requires_grad_(False)
        self.governing = GoverningHead(inputs)

    def publish(self, x, g):
        _, left, right, members = self.project_bank(x, g)
        valid = members.any(-1)
        parts = self.governing.decisions(sentence_features(x, members), valid)
        scores = self.governing.answer(parts, valid, hard=True)
        return scores.softmax(-1).transpose(1, 2), left, right, valid, g

    def forward(self, bank, day, field):
        scores, left, right, _, _ = bank
        joint = (day.unsqueeze(-1) * field.unsqueeze(-2)).flatten(-2)
        q = self.field_query(field)
        sentence = (joint @ scores.transpose(1, 2)).clamp_min(1e-30).log()
        return (
            sentence,
            q @ left.transpose(1, 2) * self.scale,
            q @ right.transpose(1, 2) * self.scale,
        )
