"""Learn day and field pointers over explicit clock occurrences in a published passage."""

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import torch
from torch import nn

from .corpus import DAYS

CLOCK = re.compile(
    r"(?<![\w:.])(?:(?P<h>1[0-2]|0?[1-9])(?:[:.](?P<m>[0-5]\d))?[ \t]*(?P<ap>[ap])(?:\.m\.?|m)"
    r"|(?P<h24>[01]\d|2[0-3]):(?P<m24>[0-5]\d)|(?P<word>noon|midday|midnight))(?!\w)",
    re.IGNORECASE,
)
DAY = re.compile(r"\b(" + "|".join(DAYS) + r")s?\b", re.IGNORECASE)
EXTRA = 12


def clock_value(literal):
    match = CLOCK.fullmatch(literal or "")
    if match is None:
        return None
    if match["word"]:
        return "00:00" if match["word"].lower() == "midnight" else "12:00"
    if match["ap"]:
        hour = int(match["h"]) % 12 + 12 * (match["ap"].lower() == "p")
        return f"{hour:02d}:{match['m'] or '00'}"
    return match.group()


def features(body, offsets, x):
    """Pool the clock and its context. Every offset indexes the original source string."""
    starts, ends = zip(*offsets, strict=True)
    matches = list(CLOCK.finditer(body))
    literals = [{"span": list(m.span()), "value": m.group()} for m in matches]
    if not matches:
        return x.new_empty(0, x.shape[-1] * 4 + EXTRA), literals
    boundaries = [-1] + [m.start() for m in re.finditer(r"[\n;]", body)] + [len(body)]
    mentions = [(m.start(), DAYS.index(m[1].title())) for m in DAY.finditer(body)]
    ranges, cues = [], []
    for i, m in enumerate(matches):
        line = bisect_left(boundaries, m.start())
        a, b = boundaries[line - 1] + 1, boundaries[line]
        first, last = bisect_right(ends, m.start()), bisect_left(starts, m.end())
        begin, end = bisect_right(ends, a), bisect_left(starts, b)
        if first >= last or begin >= end:
            raise ValueError("Clock or row has no text tokens")
        ranges.append(
            [
                (first, last),
                (begin, end),
                (max(begin, first - 5), first),
                (last, min(end, last + 5)),
            ]
        )
        days = [
            [pos for pos, d in mentions if d == day and a <= pos < b]
            for day in range(5)
        ]
        # Preserve the textual side and distance of nearby weekday mentions.
        nearby = [
            (min(positions, key=lambda p: abs(p - m.start())) - m.start()) / 64
            if positions
            else 0
            for positions in days
        ]
        before = sum(a <= v.start() < m.start() for v in matches)
        count = sum(a <= v.start() < b for v in matches)
        cues.append(
            [bool(v) for v in days]
            + [max(-1, min(1, v)) for v in nearby]
            + [min(before, 5) / 5, min(count, 6) / 6]
        )
    bounds = torch.tensor(ranges, device=x.device)
    lo, hi = bounds.unbind(-1)
    sums = torch.cat((x.new_zeros(1, x.shape[-1]), x.float().cumsum(0)), 0)
    pooled = (sums[hi] - sums[lo]) / (hi - lo).clamp_min(1)[..., None]
    return torch.cat((pooled.flatten(1), x.new_tensor(cues)), dim=-1), literals


class RangeHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 1)
        self.context = nn.Sequential(
            nn.Linear(width * 4, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.score = nn.Sequential(
            nn.Linear(96 + EXTRA, 96), nn.GELU(), nn.Linear(96, 10)
        )

    def forward(self, x):
        h = self.context(x[..., :-EXTRA])
        return self.score(torch.cat((h, x[..., -EXTRA:]), -1))


@dataclass
class RangeBank:
    parent: tuple
    x: torch.Tensor
    use_ranges: bool
    body: str | None = None
    spans: list | None = None
    choices: torch.Tensor | None = None


class ClockRangeReader(nn.Module):
    def __init__(self, parent, width):
        super().__init__()
        self.parent = parent.requires_grad_(False)
        self.ranges = RangeHead(width)

    def publish(self, x, g):
        if len(x) != 1:
            raise ValueError("Publish one complete READ at a time")
        states = x[0, g[0] >= 0]
        return RangeBank(
            self.parent.publish(x, g),
            states,
            bool(self.ranges.gate(states.mean(0)) >= 0),
        )

    def extract(self, bank, day, field, body, offsets):
        f = int(field.argmax(-1).item())
        if not bank.use_ranges or f == 2:
            return self.parent.extract(bank.parent, day, field, body, offsets)
        if bank.body is None:
            x, bank.spans = features(body, offsets, bank.x)
            scores = self.ranges(x)
            bank.choices = torch.cat((scores.new_zeros(1, 10), scores)).argmax(0)
            bank.body = body
        if bank.body != body:
            raise ValueError("Clock pointers belong to a different READ")
        k = int(bank.choices[int(day.argmax(-1).item()) * 2 + f])
        return bank.spans[k - 1] if k else None
