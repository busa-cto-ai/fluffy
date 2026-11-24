"""Learned causal acoustic detectors pooled over a single user utterance."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_b.composed_times.code.model import TimePolicy
from experiments.phase_b.owned_duplex.code.model import DIM

SPAN = 8


class IntentMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv1d(30, 64, 12, stride=4),
            nn.GELU(),
            nn.Conv1d(64, DIM, 6),
            nn.Tanh(),
        )
        self.request = nn.Linear(DIM, 2)
        self.identity = nn.Linear(DIM, 3)
        self.snapshot = nn.Linear(DIM, DIM)

    def observations(self, frames, encoder=None):
        # Each output sees exactly eight 40 ms frames ending at the current tick.
        bands = frames.reshape(len(frames), -1, 30)
        bands = F.normalize(bands, dim=-1, eps=0.1) * 4
        bands = F.pad(bands.transpose(1, 2), (4 * (SPAN - 1), 0))
        layer = self.local if encoder is None else encoder
        return layer(bands).transpose(1, 2)

    def update(self, history, pooled):
        local = self.observations(history[:, -SPAN:])[:, -1]
        return local if pooled is None else torch.maximum(pooled, local)


class UtterancePolicy(TimePolicy):
    def __init__(self, units, segments, hours, minutes):
        super().__init__(units, segments, hours, minutes)
        self.intent = IntentMemory()

    def tool_snapshot(self, state, recent, summary, duration, quiet):
        if duration <= 24:
            return super().tool_snapshot(state, recent, summary, duration, quiet)
        if quiet < 5 or self.intent.request(summary).argmax(-1).item() != 1:
            return None
        if self.intent.identity(summary).argmax(-1).item() == 0:
            return None
        return self.intent.snapshot(summary)
