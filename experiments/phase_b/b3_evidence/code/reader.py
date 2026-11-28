"""Read an immutable bank of contextual passage tokens using an acoustic turn state."""

import torch
from torch import nn

from src.context import Candidate, Passage
from src.evidence import PassageEncoder
from src.text import CrossRead, pack

from .data import ANSWERS


def passage(text, slot):
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 256:
        raise ValueError("Expected a nonempty passage of at most 256 UTF-8 bytes")
    row = Candidate(f"sheet-{slot}", 1, "Visitor handbook", None, ("entry",), 2**31)
    return Passage("supplied", row, "entry", text, False, 2**31)


class BytePassage(nn.Module):
    """Forward byte-GRU comparison with the same token-bank/read interface."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(257, 64)
        self.gru = nn.GRU(64, 128, batch_first=True)
        self.kv = nn.Linear(128, 2 * width)

    def contextual_states(self, record, byte_limit, pinned):
        prefix = (
            record.row.source + " " + record.row.title + " " + record.section + " "
        ).encode()
        body = record.text.encode()[:byte_limit]
        tokens = torch.tensor([*prefix, 256, *body], device=self.kv.weight.device)
        return self.gru(self.embed(tokens)[None])[0][0, -len(body) :]


class GroundedReader(nn.Module):
    def __init__(self, encoder="bert", width=64, *, bert_dir=None):
        super().__init__()
        self.encoder = (
            PassageEncoder(width, directory=bert_dir)
            if encoder == "bert"
            else BytePassage(width)
        )
        if encoder == "bert":
            self.encoder.bert.requires_grad_(False)
        self.audio = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, width), nn.Tanh())
        self.read = CrossRead(width, width)
        self.null = nn.Parameter(torch.zeros(1, 2 * width))
        self.answer = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 96),
            nn.GELU(),
            nn.Linear(96, len(ANSWERS)),
        )

    def bank(self, texts, cache=None):
        if len(texts) > 2:
            raise ValueError("The supplied working bank holds at most two passages")
        if not texts:
            return None
        entries = []
        for i, text in enumerate(texts):
            record = passage(text, i)
            key = (text, i)
            if cache is None:
                states = self.encoder.contextual_states(record, 256, False)
            else:
                if key not in cache:
                    with torch.no_grad():
                        cache[key] = self.encoder.contextual_states(
                            record, 256, False
                        ).detach()
                states = cache[key]
            entries.append((record.identity, self.encoder.kv(states).chunk(2, -1)))
        entries.append((("no applicable fact",), self.null.chunk(2, -1)))
        return pack(entries)

    def forward(self, acoustic, bank):
        return self.answer(self.read(self.audio(acoustic), bank))
