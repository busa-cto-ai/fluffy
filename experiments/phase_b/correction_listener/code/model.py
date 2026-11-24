"""Retain average acoustic context alongside maximum responses for a request decision."""

from copy import deepcopy

import torch
from torch import nn

from experiments.phase_b.neural_speech.code.model import NeuralSpeechPolicy
from experiments.phase_b.owned_duplex.code.model import DIM
from experiments.phase_b.utterance_memory.code.model import SPAN, IntentMemory


class ContextMemory(IntentMemory):
    def __init__(self):
        super().__init__()
        self.context_gate = nn.Sequential(
            nn.Linear(DIM * 2, 64), nn.GELU(), nn.Linear(64, 2)
        )

    def update(self, history, summary):
        observation = self.observations(history[:, -SPAN:])[:, -1]
        if summary is None:
            return torch.cat(
                [observation, observation, torch.ones_like(observation[:, :1])], -1
            )
        maximum, average, count = summary.split([DIM, DIM, 1], dim=-1)
        count = count + 1
        return torch.cat(
            [
                torch.maximum(maximum, observation),
                average + (observation - average) / count,
                count,
            ],
            -1,
        )


class ContextPolicy(NeuralSpeechPolicy):
    def __init__(self, *args):
        super().__init__(*args)
        self.intent = ContextMemory()

    def tool_snapshot(self, state, recent, summary, duration, quiet):
        if duration <= 24:
            return super().tool_snapshot(state, recent, summary, duration, quiet)
        if (
            quiet < 5
            or self.intent.context_gate(summary[:, :-1]).argmax(-1).item() != 1
        ):
            return None
        maximum = summary[:, :DIM]
        if self.intent.identity(maximum).argmax(-1).item() == 0:
            return None
        return self.intent.snapshot(maximum)


class RepairMemory(IntentMemory):
    def __init__(self):
        super().__init__()
        # The original observations still supply the frozen name and query heads.
        self.repair_local = deepcopy(self.local)
        self.repair_gate = nn.Sequential(
            nn.Linear(2 * DIM, 64), nn.GELU(), nn.Linear(64, 2)
        )

    def repair_observations(self, frames):
        return self.observations(frames, self.repair_local)

    def update(self, history, summary):
        history = history[:, -SPAN:]
        base = self.observations(history)[:, -1]
        cue = self.repair_observations(history)[:, -1]
        if summary is None:
            return torch.cat([base, cue, cue, torch.ones_like(base[:, :1])], -1)
        peak, maximum, mean, count = summary.split([DIM, DIM, DIM, 1], dim=-1)
        count = count + 1
        return torch.cat(
            [
                torch.maximum(peak, base),
                torch.maximum(maximum, cue),
                mean + (cue - mean) / count,
                count,
            ],
            -1,
        )


class RepairPolicy(NeuralSpeechPolicy):
    def __init__(self, *args):
        super().__init__(*args)
        self.intent = RepairMemory()

    def tool_snapshot(self, state, recent, summary, duration, quiet):
        return super().tool_snapshot(state, recent, summary[:, :DIM], duration, quiet)

    def repair_snapshot(self, state, recent, summary, duration, quiet):
        if duration <= 16:
            return self.tool_snapshot(state, recent, summary, duration, quiet)
        if (
            quiet < 5
            or self.intent.repair_gate(summary[:, DIM:-1]).argmax(-1).item() != 1
        ):
            return None
        peak = summary[:, :DIM]
        if self.intent.identity(peak).argmax(-1).item() == 0:
            return None
        return self.intent.snapshot(peak)
