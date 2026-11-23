"""Shared temporal state with a separate, optional evidence read on the speech path."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    width: int = 64
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    window: int = 8
    embedding: int = 32
    books: int = 8
    vocab: int = 2048
    records: int = 2
    excerpt_bytes: int = 96
    source_keys: bool = False  # Missing in the original text-only preset.

    def __post_init__(self):
        if (
            min(v for k, v in vars(self).items() if k != "source_keys") < 1
            or self.width % (2 * self.heads)
            or self.heads % self.kv_heads
        ):
            raise ValueError(
                "Expected positive sizes, even head width and divisible GQA groups"
            )


class TemporalBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        head_dim = c.width // c.heads
        self.norm = nn.LayerNorm(c.width)
        self.qkv = nn.Linear(c.width, (c.heads + 2 * c.kv_heads) * head_dim, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, 4 * c.width),
            nn.GELU(),
            nn.Linear(4 * c.width, c.width),
        )
        self.register_buffer(
            "freq",
            10000 ** (-torch.arange(0, head_dim, 2).float() / head_dim),
            persistent=False,
        )

    def rotate(self, x, angles):
        a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
        co, si = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        return torch.stack((a * co - b * si, b * co + a * si), -1).flatten(-2)

    def forward(self, x, offset, cache):
        c = self.c
        length = len(x)
        q, k, v = (
            self.qkv(self.norm(x))
            .view(length, -1, c.width // c.heads)
            .transpose(0, 1)
            .split([c.heads, c.kv_heads, c.kv_heads], 0)
        )
        ticks = torch.arange(offset, offset + length, device=x.device)
        angles = ticks[:, None] * self.freq
        q, k = self.rotate(q, angles), self.rotate(k, angles)
        if cache is not None:
            k = torch.cat([cache[0], k], 1)
            v = torch.cat([cache[1], v], 1)
        keys = torch.arange(
            offset + length - k.size(1), offset + length, device=x.device
        )
        distance = ticks[:, None] - keys
        visible = (distance >= 0) & (distance < c.window)
        groups = c.heads // c.kv_heads
        attended = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(groups, 0),
            v.repeat_interleave(groups, 0),
            attn_mask=visible,
        )
        x = x + self.out(attended.transpose(0, 1).reshape(length, c.width))
        # Clone slices so a short cache cannot retain a whole prompt's storage.
        keep = min(c.window - 1, k.size(1))
        start = k.size(1) - keep
        return x + self.ff(x), (
            k[:, start:].contiguous().clone(),
            v[:, start:].contiguous().clone(),
        )


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.codes = nn.Embedding(c.books * (c.vocab + 2), c.embedding)
        self.register_buffer(
            "book_offsets", torch.arange(c.books) * (c.vocab + 2), persistent=False
        )
        self.input = nn.Linear(c.embedding * 2, c.width)
        self.status = nn.Embedding(6, c.width)
        self.handles = nn.Linear(2, c.width, bias=False)
        self.blocks = nn.ModuleList(TemporalBlock(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        self.action = nn.Linear(c.width, 3)  # none, SEARCH, READ
        self.op = nn.Embedding(3, c.embedding)
        self.query = nn.GRUCell(c.embedding, c.width)
        self.argument = nn.Linear(c.width, 2)  # constrained fixture identifiers
        self.bytes = nn.Embedding(256, c.embedding)
        self.text = nn.GRU(c.embedding, c.embedding, batch_first=True)
        self.kv = nn.Linear(c.embedding, 2 * c.embedding)
        self.read_query = nn.Linear(c.width, c.embedding)
        self.read_out = nn.Linear(c.embedding, c.width, bias=False)
        self.read_gate = nn.Linear(c.width, c.width)
        self.voice = nn.Linear(
            c.width, 2
        )  # silence or voiced, independent of tool action
        self.depth_start = nn.Linear(c.width, c.embedding)
        self.depth = nn.GRUCell(c.embedding, c.embedding)
        self.book_heads = nn.ModuleList(
            nn.Linear(c.embedding, c.vocab) for _ in range(c.books)
        )

    def core(self, user, previous, status, handles, offset=0, caches=None):
        def embed(codes):
            return self.codes(codes + self.book_offsets).sum(-2) / math.sqrt(
                self.c.books
            )

        x = (
            self.input(torch.cat((embed(user), embed(previous)), -1))
            + self.status(status)
            + self.handles(handles.float())
        )
        next_caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, offset, None if caches is None else caches[i])
            next_caches.append(cache)
        return self.norm(x), next_caches

    def encode_record(self, text, source=None):
        raw = list(text.encode("utf-8")[: self.c.excerpt_bytes])
        if not raw:
            raise ValueError("Expected a nonempty evidence excerpt")
        ids = self.book_offsets.new_tensor(raw)
        features, _ = self.text(self.bytes(ids)[None])
        keys, values = self.kv(features[0]).chunk(2, -1)
        if self.c.source_keys:
            # The runtime has already validated the handle. Tag every key so
            # exchanging two excerpts across handles changes the attention read.
            if not source:
                raise ValueError("A source-keyed excerpt needs a source ID")
            source_ids = ids.new_tensor(list(source.encode("utf-8")))
            _, hidden = self.text(self.bytes(source_ids)[None])
            source_key, _ = self.kv(hidden[0]).chunk(2, -1)
            keys = keys + source_key
        return keys, values

    def read(self, state, records, enabled=True):
        if not enabled or not records:
            return state
        if len(records) > self.c.records:
            raise ValueError("Evidence slot cap exceeded")
        keys, values = zip(*records)
        weights = (
            self.read_query(state) @ torch.cat(keys).T / math.sqrt(self.c.embedding)
        )
        return state + self.read_gate(state).sigmoid() * self.read_out(
            weights.softmax(-1) @ torch.cat(values)
        )

    def operations(self, state, handles):
        logits = self.action(state)
        read = logits[:, 2:].masked_fill(
            ~handles.any(-1, keepdim=True), torch.finfo(logits.dtype).min
        )
        return torch.cat([logits[:, :2], read], -1)

    def arguments(self, state, operation):
        return self.argument(self.query(self.op(operation), state))

    def speech(self, state, targets=None):
        depth = self.depth_start(state)
        logits = []
        for i, head in enumerate(self.book_heads):
            pred = head(depth)
            logits.append(pred)
            if i + 1 < len(self.book_heads):
                token = pred.argmax(-1) if targets is None else targets[:, i]
                depth = self.depth(self.codes(token + self.book_offsets[i]), depth)
        return self.voice(state), torch.stack(logits, 1)
