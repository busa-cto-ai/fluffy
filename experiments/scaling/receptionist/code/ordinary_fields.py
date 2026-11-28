"""Publish independent opening, closing and room pointers for a single ordinary rule."""

import torch
from torch import nn
from torch.nn import functional as F

from .operator_reader import OperatorReader


class OrdinaryFields(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.GELU()
        )
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.gate = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1)
        )
        self.start = nn.Linear(width, 3)
        self.end = nn.Linear(width, 3)
        self.absent = nn.Linear(width * 2, 3)

    def forward(self, x, g):
        valid = g >= 0
        h = self.project(x) * valid[:, :, None]
        h = h + F.gelu(self.local(h.transpose(1, 2)).transpose(1, 2))
        mean = (h * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        summary = torch.cat((mean, h.masked_fill(~valid[:, :, None], -1e4).amax(1)), -1)
        first = self.start(h).transpose(1, 2).masked_fill(~valid[:, None], -1e4)
        last = self.end(h).transpose(1, 2).masked_fill(~valid[:, None], -1e4)
        start = torch.cat((self.absent(summary).unsqueeze(-1), first), -1)
        return self.gate(summary).squeeze(-1), start, last


class OrdinaryFieldReader(OperatorReader):
    def __init__(self, inputs, kind):
        super().__init__(inputs, kind)
        self.requires_grad_(False)
        self.ordinary = OrdinaryFields(inputs)

    def publish(self, x, g):
        scores, lk, rk, valid, _ = super().publish(x, g)
        gate, first, end = self.ordinary(x, g)
        members = (
            g[:, None, :] == torch.arange(valid.size(1), device=g.device)[None, :, None]
        )
        by_sentence = first[:, :, :1]  # null remains available for each field
        best = first[:, :, None, 1:].masked_fill(~members[:, None], -1e4).amax(-1)
        distribution = (
            torch.cat((by_sentence, best), -1)
            .softmax(-1)
            .repeat(1, 5, 1)
            .transpose(1, 2)
        )
        active = gate > 0
        scores = torch.where(active[:, None, None], distribution, scores)
        return scores, lk, rk, valid, active, first[:, :, 1:], end, g

    def forward(self, bank, day, field):
        scores, lk, rk, valid, active, first, last, g = bank
        sentence, left, right = super().forward((scores, lk, rk, valid, g), day, field)
        return (
            sentence,
            torch.where(active[:, None, None], field @ first, left),
            torch.where(active[:, None, None], field @ last, right),
        )
