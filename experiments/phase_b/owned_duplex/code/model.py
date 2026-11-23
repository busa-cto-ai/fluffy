"""Small speech policy, constrained symbolic decoder and gated evidence attention."""

import re

import torch
from torch import nn

RATE = 24000
FRAME = 960
WINDOW = 36
DIM = 48
IDS = ("A148", "A184")
TEXT = (
    "<pad>",
    "<unk>",
    "<empty>",
    "departure",
    "departed",
    "rotterdam",
    "at",
    "moved",
    "to",
    "utc",
    "09:15",
    "14:30",
    "the",
    "scheduled",
    "time",
    "is",
)
MAX_TOKENS = 24


def record_tokens(text):
    words = re.findall(r"\d{2}:\d{2}|[a-z]+", text.lower())[:MAX_TOKENS]
    ids = [TEXT.index(w) if w in TEXT else 1 for w in words] or [2]
    return torch.tensor(ids + [0] * (MAX_TOKENS - len(ids)))


def features(frames):
    """Four short spectra per tick. All samples are already available at this tick."""
    frames = frames.float().reshape(*frames.shape[:-1], 4, 240) / 32768
    spectrum = torch.fft.rfft(frames * torch.hann_window(240), dim=-1).abs()[..., 1:]
    bands = spectrum.unflatten(-1, (30, 4)).mean(-1)
    return (bands * 10).log1p().flatten(-2)


class QueryDecoder(nn.Module):
    # BOS, SEARCH, READ, A148, A184, END. Runtime constrains each token position.
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(6, DIM)
        self.cell = nn.GRUCell(DIM, DIM)
        self.out = nn.Linear(DIM, 6)

    def step(self, state, token):
        state = self.cell(self.embed(token), state)
        return state, self.out(state)

    def argument_logits(self, state, op):
        token = torch.zeros(len(state), dtype=torch.long)
        state, _ = self.step(state, token)
        _, logits = self.step(state, token + op)
        return logits[:, 3:5]

    def decode(self, snapshot, op, allowed):
        state = snapshot
        prev = torch.zeros(1, dtype=torch.long)
        sequence = []
        for choices in ([op], [3 + i for i in allowed], [5]):
            state, logits = self.step(state, prev)
            token = choices[int(logits[0, choices].argmax())]
            sequence.append(token)
            prev.fill_(token)
        return sequence[1] - 3


class Policy(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.input_proj = nn.Linear(120, DIM)
        self.audio = nn.Embedding(units, DIM)
        self.position = nn.Parameter(torch.randn(WINDOW, DIM) * 0.02)
        layer = nn.TransformerEncoderLayer(DIM, 4, DIM * 2, dropout=0, batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.register_buffer(
            "causal", torch.ones(WINDOW, WINDOW, dtype=torch.bool).triu(1)
        )
        self.gate = nn.Linear(DIM, 2)
        self.query = QueryDecoder()
        self.words = nn.Embedding(len(TEXT), DIM, padding_idx=0)
        self.encoder = nn.GRU(DIM, DIM, batch_first=True)
        self.cross = nn.MultiheadAttention(DIM, 4, batch_first=True)
        self.mix = nn.Linear(DIM, DIM)
        self.speech = nn.Sequential(
            nn.Linear(DIM * 2, DIM * 3), nn.GELU(), nn.Linear(DIM * 3, units)
        )

    tokenize = staticmethod(record_tokens)

    def wants_tool(self, state, recent):
        return self.gate(state).argmax().item() == 1

    def tool_snapshot(self, state, recent, summary, duration, quiet):
        return state if self.wants_tool(state, recent) else None

    def core(self, acoustic, previous):
        x = self.input_proj(acoustic) + 0.1 * self.audio(previous) + self.position
        return self.temporal(x, mask=self.causal, is_causal=True)[:, -1]

    def evidence(self, tokens):
        hidden, _ = self.encoder(self.words(tokens))
        return hidden, tokens.eq(0)

    def output(self, state, previous, memory, padding):
        read, _ = self.cross(
            state[:, None], memory, memory, key_padding_mask=padding, need_weights=False
        )
        fused = state + self.mix(state).sigmoid() * read[:, 0]
        return self.speech(torch.cat([fused, self.audio(previous)], dim=-1))
