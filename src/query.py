"""Constrained UTF-8 query head. EOS is a separate categorical outcome."""

import torch
from torch import nn

EOS = 256
BOS = 257


class Grammar:
    def __init__(self):
        self.data = bytearray()
        self.remaining = 0
        self.lo, self.hi = 128, 191

    def allowed(self, device, cap):
        room = cap - len(self.data)
        mask = torch.zeros(257, dtype=torch.bool, device=device)
        if self.remaining:
            mask[self.lo : self.hi + 1] = True
            if room == 1:
                # Only the last continuation can finish here. Preserve a legal
                # nonempty EOS even if the generated prefix consists of spaces.
                for byte in range(self.lo, self.hi + 1):
                    if not (self.data + bytes([byte])).decode().strip():
                        mask[byte] = False
        else:
            if room:
                mask[32:127] = True
                if room == 1 and not self.data.decode().strip():
                    mask[32] = False
            if room >= 2:
                mask[194:224] = True
            if room >= 3:
                mask[224:240] = True
            if room >= 4:
                mask[240:245] = True
            mask[EOS] = bool(self.data.decode().strip())
        return mask

    def append(self, b):
        self.data.append(b)
        if self.remaining:
            self.remaining -= 1
            self.lo, self.hi = 128, 191
        elif b >= 194:
            self.remaining = 1 if b < 224 else 2 if b < 240 else 3
            self.lo = {224: 160, 240: 144}.get(b, 128)
            self.hi = {237: 159, 244: 143}.get(b, 191)


class QueryHead(nn.Module):
    def __init__(self, width, d, *, condition_each_step=False):
        super().__init__()
        self.condition_each_step = condition_each_step
        self.init = nn.Linear(width, d)
        self.tokens = nn.Embedding(258, d)
        self.cell = nn.GRUCell(d, d)
        self.out = nn.Linear(d, 257)

    def forward(self, state, target=None, cap=256):
        labels = None if target is None else [*target.encode(), EOS]
        grammar = Grammar()
        context = self.init(state)
        hidden = context
        token = BOS
        logits = []
        for i in range(cap + 1):
            idx = torch.tensor([token], device=hidden.device)
            embedding = self.tokens(idx)
            hidden = self.cell(
                embedding + context if self.condition_each_step else embedding, hidden
            )
            valid = grammar.allowed(hidden.device, cap)
            # A Unicode whitespace scalar can itself occupy the last bytes.
            # Constrain new queries to a non-space ASCII or non-whitespace scalar.
            pred = self.out(hidden)[0].masked_fill(~valid, float("-inf"))
            token = int(pred.argmax()) if labels is None else labels[i]
            if not bool(valid[token]):
                raise ValueError("Query violates permitted UTF-8 grammar")
            logits.append(pred)
            if token == EOS:
                return grammar.data.decode(), torch.stack(logits)
            grammar.append(token)
        raise ValueError("Query did not terminate")
