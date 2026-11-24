"""Utterance verification and a frame decoder for recombinable spoken times."""

import re

import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_b.owned_duplex.code.model import DIM, Policy


def signature(recent):
    """Normalize the speech duration and level before classifying this utterance."""
    bands = recent.reshape(-1, 30)
    energy = bands.square().mean(1)
    active = (energy > energy.max() * 0.015).nonzero().flatten()
    if not len(active):
        return bands.new_zeros(20 * 30)
    voiced = bands[active[0] : active[-1] + 1]
    scaled = F.interpolate(voiced.T[None], size=20, mode="linear", align_corners=False)
    return F.normalize(scaled.flatten(), dim=0) * 12


class TimePolicy(Policy):
    def __init__(self, units, segments, hours, minutes):
        super().__init__(units)
        self.hours, self.minutes = hours, minutes
        self.verifier = nn.Sequential(nn.Linear(600, 96), nn.GELU(), nn.Linear(96, 3))
        self.words = nn.Embedding(2 + len(hours) + len(minutes), DIM)
        self.encoder = nn.Sequential(nn.Linear(DIM, DIM), nn.Tanh())
        # All completed hours give the speech head the same cue to speak the minute.
        last = torch.arange(units)
        for names in (hours, minutes):
            for word in names:
                last[segments[word][-1]] = segments[names[0]][-1]
        self.register_buffer("speech_previous", last)
        self.register_buffer("command_refs", None, persistent=False)
        self.register_buffer("negative_refs", None, persistent=False)
        self.minimum_margin = 0.0
        self.slot_query = nn.Linear(DIM, DIM)

    def tokenize(self, text):
        matches = re.findall(r"(?<![\d:])(\d{2}):(\d{2})(?![\d:])", text)
        if len(matches) == 1:
            hour, minute = matches[0]
            if hour in self.hours and minute in self.minutes:
                return torch.tensor(
                    [
                        2 + self.hours.index(hour),
                        2 + len(self.hours) + self.minutes.index(minute),
                    ]
                )
        return torch.tensor([1, 1])

    def wants_tool(self, state, recent):
        if not super().wants_tool(state, recent):
            return False
        sig = signature(recent)
        probability = self.verifier(sig).softmax(-1)
        if probability[1:].max().item() < 0.8:
            return False
        if self.command_refs is None:
            return True
        unit = F.normalize(sig, dim=0)
        margin = (self.command_refs @ unit).max() - (self.negative_refs @ unit).max()
        return margin.item() >= self.minimum_margin

    def evidence(self, tokens):
        return self.encoder(self.words(tokens)), torch.zeros_like(
            tokens, dtype=torch.bool
        )

    def output(self, state, previous, memory, padding):
        prev = self.audio(self.speech_previous[previous])
        query = state + self.slot_query(prev)
        read, _ = self.cross(
            query[:, None], memory, memory, key_padding_mask=padding, need_weights=False
        )
        fused = state + self.mix(state).sigmoid() * read[:, 0]
        return self.speech(torch.cat([fused, prev], dim=-1))
