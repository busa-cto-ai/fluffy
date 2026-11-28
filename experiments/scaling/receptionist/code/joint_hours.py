"""Score the opening and closing occurrences of one weekday over the complete READ."""

import re
from dataclasses import dataclass

import torch
from torch import nn

from .corpus import DAYS
from .range_reader import EXTRA, features

WEEK = (*DAYS, "Saturday", "Sunday")
NAME = "(?:" + "|".join(WEEK) + ")s?"
DAY_GROUP = re.compile(
    rf"\b(?:(?P<a>{NAME})(?:\s*(?:[-–—]|to|through|until)\s*(?P<b>{NAME}))?|(?P<group>weekdays?|weekends?))\b",
    re.IGNORECASE,
)


def mentions(body):
    rows = []
    for match in DAY_GROUP.finditer(body):
        if match["group"]:
            days = (
                range(5)
                if match["group"].lower().startswith("weekday")
                else range(5, 7)
            )
        else:
            first = WEEK.index(match["a"].title().removesuffix("s"))
            last = WEEK.index((match["b"] or match["a"]).title().removesuffix("s"))
            days = [(first + j) % 7 for j in range((last - first) % 7 + 1)]
        rows.append((match.start(), match.end(), set(days)))
    return rows


def clock_inputs(parent, body, offsets, states):
    v, spans = features(body, offsets, states)
    prior = parent.ranges(v).reshape(len(v), 5, 2)
    structure = []
    groups = mentions(body)
    for span in spans:
        left, right = span["span"]
        before = [r for r in groups if r[1] <= left]
        after = [r for r in groups if r[0] >= right]
        pair = [
            (before[-1], left - before[-1][1]) if before else (None, 0),
            (after[0], after[0][0] - right) if after else (None, 0),
        ]
        days = []
        for d in range(5):
            cues = []
            for entry, dist in pair:
                if entry is None:
                    cues.extend([0, 0, 0])
                else:
                    lo, hi = (entry[1], left) if entry[1] <= left else (right, entry[0])
                    cues.extend(
                        [
                            1 if d in entry[2] else -1,
                            1 / (1 + dist / 16),
                            int("\n" not in body[lo:hi]),
                        ]
                    )
            days.append(cues)
        structure.append(days)
    rel = v.new_tensor(structure).reshape(len(v), 5, 6)
    return v, rel, prior, spans


class HoursHead(nn.Module):
    def __init__(self, width, paired):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(width * 4 + EXTRA, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.day = nn.Sequential(nn.Linear(96 + 6 + 2, 64), nn.GELU())
        self.unary = nn.Linear(64, 2)
        nn.init.zeros_(self.unary.weight)
        nn.init.zeros_(self.unary.bias)
        self.paired = paired
        if paired:
            self.open_key = nn.Linear(64, 24)
            self.close_key = nn.Linear(64, 24)
            nn.init.zeros_(self.close_key.weight)
            nn.init.zeros_(self.close_key.bias)
            # Signed printed distance, including reversed and non-adjacent evidence.
            self.distance = nn.Parameter(torch.zeros(9))

    def forward(self, x, rel, prior, valid):
        n = x.shape[1]
        h = self.project(x)[:, :, None, :].expand(-1, -1, 5, -1)
        h = self.day(torch.cat((h, rel, prior.clamp(-12, 12) / 6), -1))
        unary = (self.unary(h) + prior).transpose(1, 2)
        unary = torch.cat((unary.new_zeros(len(x), 5, 1, 2), unary), dim=2)
        valid = torch.nn.functional.pad(valid, (1, 0), value=True)
        unary = unary.masked_fill(~valid[:, None, :, None], -1e4)
        joint = unary[..., 0, None] + unary[..., 1].unsqueeze(-2)
        if self.paired:
            a = self.open_key(h).transpose(1, 2)
            b = self.close_key(h).transpose(1, 2)
            pos = torch.arange(n, device=x.device)
            distance = self.distance[(pos[None, :] - pos[:, None]).clamp(-4, 4) + 4]
            relation = (a @ b.transpose(-1, -2)) / (24**0.5) + distance
            joint = joint + torch.nn.functional.pad(relation, (1, 0, 1, 0))
        return joint.masked_fill(
            ~(valid[:, :, None] & valid[:, None, :])[:, None], -1e4
        )


def restrict(scores, prior):
    """Same weights with the old top-two and old abstention reinstated per field."""
    n = prior.size(1)
    eligible = torch.zeros_like(prior, dtype=torch.bool)
    indices = prior.argsort(dim=1, descending=True, stable=True)[:, :2]
    eligible.scatter_(1, indices, True)
    if n:
        eligible &= prior.amax(dim=1, keepdim=True) > 0
    mask = torch.nn.functional.pad(eligible.transpose(1, 2), (0, 0, 1, 0), value=True)
    return scores.masked_fill(
        ~(mask[..., 0, None] & mask[..., 1].unsqueeze(-2)), float("-inf")
    )


@dataclass
class HoursBank:
    base: object
    body: str | None = None
    spans: list | None = None
    pairs: torch.Tensor | None = None


class HoursReader(nn.Module):
    def __init__(self, parent, width, paired, shortlist=False):
        super().__init__()
        self.parent = parent.requires_grad_(False)
        self.hours = HoursHead(width, paired)
        self.shortlist = shortlist

    def publish(self, x, g):
        return HoursBank(self.parent.publish(x, g))

    @torch.inference_mode()
    def extract(self, bank, day, field, body, offsets):
        d, f = int(day.argmax(-1).item()), int(field.argmax(-1).item())
        if f == 2 or not bank.base.use_ranges:
            return self.parent.extract(bank.base, day, field, body, offsets)
        if bank.body is None:
            x, rel, p, bank.spans = clock_inputs(
                self.parent, body, offsets, bank.base.x
            )
            count = len(x) + 1
            scores = self.hours(
                x[None],
                rel[None],
                p[None],
                torch.ones(1, len(x), device=x.device, dtype=torch.bool),
            )
            if self.shortlist:
                scores = restrict(scores, p[None])
            top = scores[0].flatten(1).argmax(-1)
            bank.pairs = torch.stack((top // count, top % count), -1)
            bank.body = body
        if body != bank.body:
            raise ValueError("Hours belong to a different READ")
        idx = int(bank.pairs[d, f])
        return bank.spans[idx - 1] if idx else None
