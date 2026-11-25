"""Causal Mimi-to-intent listener for the two-color B2 correction panel."""

import torch
from torch import nn

LABELS = ("other", "red", "blue")
DIRECT_CLASSES = len(LABELS)
QUIET_TICKS = 4
RMS_GATE = 0.006


def features(codec, codes):
    q = codec.model.quantizer
    semantic = q.rvq_first.decode(codes[:, :1])
    acoustic = q.decode(codes)
    return torch.cat([semantic, acoustic], dim=1).transpose(1, 2)


class Listener(nn.Module):
    def __init__(self, inputs, width=96, classes=DIRECT_CLASSES):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.GELU()
        )
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.readout = nn.Linear(width * 2, classes)

    def representation(self, x, lengths):
        states, _ = self.temporal(self.project(x))
        mask = torch.arange(x.shape[1], device=x.device)[None] >= lengths[:, None]
        peak = states.masked_fill(mask[..., None], -torch.inf).amax(1)
        last = states[torch.arange(x.shape[0], device=x.device), lengths - 1]
        return torch.cat([last, peak], -1)

    def forward(self, x, lengths):
        return self.readout(self.representation(x, lengths))
