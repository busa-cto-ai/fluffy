"""Read a complete token bank with the question's acoustic states, then copy a clock."""

from dataclasses import dataclass

import torch
from torch import nn

from .range_reader import CLOCK


def clock_tokens(body, offsets):
    spans = [{"span": list(m.span()), "value": m.group()} for m in CLOCK.finditer(body)]
    membership = torch.zeros(len(spans), len(offsets), dtype=torch.bool)
    for i, span in enumerate(spans):
        left, right = span["span"]
        membership[i] = torch.tensor([a < right and b > left for a, b in offsets])
    if not membership.any(1).all():
        raise ValueError("Clock has no token in the accepted READ")
    return spans, membership


class ServiceAttention(nn.Module):
    def __init__(self, mode, width=48):
        super().__init__()
        if mode not in ("slots", "speech"):
            raise ValueError(mode)
        self.mode = mode
        self.pool = nn.Linear(192, 1)
        self.query = nn.Linear(192 + 5 + 2, width)
        self.keys = nn.Linear(768, width)
        self.values = nn.Linear(768, width)
        self.copy_key = nn.Linear(768, width)
        self.null = nn.Parameter(torch.randn(width) * 0.1)
        self.scale = width**-0.5

    def publish(self, tokens):
        return self.keys(tokens), self.values(tokens), self.copy_key(tokens)

    def forward(self, speech, valid_speech, slots, bank, valid_text, clocks):
        weight = self.pool(speech).squeeze(-1).masked_fill(~valid_speech, -torch.inf)
        utterance = (weight.softmax(1)[:, None] @ speech).squeeze(1)
        if self.mode == "slots":
            utterance = torch.zeros_like(utterance)
        query = self.query(torch.cat((utterance, slots), -1))
        keys, values, token_keys = bank
        address = ((keys * query[:, None]).sum(-1) * self.scale).masked_fill(
            ~valid_text, -torch.inf
        )
        # Only the weighted passage values condition the source-offset decision.
        context = address.softmax(1)[:, None] @ values
        mask = clocks.to(token_keys.dtype)
        copy = (mask @ token_keys) / mask.sum(-1, keepdim=True).clamp_min(1)
        scores = (context * copy).sum(-1).masked_fill(~clocks.any(-1), -torch.inf)
        return (
            torch.cat(((context[:, 0] * self.null).sum(-1, keepdim=True), scores), 1)
            * self.scale
        )


@dataclass
class ServiceBank:
    parent: object
    kv: tuple
    speech: torch.Tensor | None = None


class FusionReader(nn.Module):
    requires_acoustic_states = True

    def __init__(self, parent, mode):
        super().__init__()
        self.parent = parent.requires_grad_(False)
        self.head = ServiceAttention(mode)

    def publish(self, x, groups):
        return ServiceBank(self.parent.publish(x, groups), self.head.publish(x))

    def bind_speech(self, bank, states):
        bank.speech = states

    def extract(self, bank, day, field, body, offsets):
        if field.argmax(-1).item() == 2:
            return self.parent.extract(bank.parent, day, field, body, offsets)
        spans, mask = clock_tokens(body, offsets)
        if not spans:
            return None
        speech = bank.speech
        if speech is None:
            raise ValueError("Missing acoustic query for this READ")
        score = self.head(
            speech,
            torch.ones_like(speech[:, :, 0], dtype=torch.bool),
            torch.cat((day[:, 0], field[:, 0, :2]), -1),
            bank.kv,
            torch.ones_like(bank.kv[0][:, :, 0], dtype=torch.bool),
            mask[None].to(speech.device),
        )
        index = score.argmax(1).item()
        return spans[index - 1] if index else None
