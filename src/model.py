"""Shared temporal state with a separate, optional evidence read on the speech path."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .context import STATUS
from .query import QueryHead
from .text import Bank, CrossRead, TextEncoder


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
    pins: int = 2
    role_bytes: int = 128
    memory: int = 32

    def __post_init__(self):
        if self.excerpt_bytes > 320:
            raise ValueError(
                "Maximum 320 excerpt bytes reserves BERT positions for the typed metadata"
            )
        if (
            min(vars(self).values()) < 1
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
        # Accept [T,W] in live sessions and [B,T,W] in the remote trainer.
        length = x.size(-2)
        q, k, v = (
            self.qkv(self.norm(x))
            .unflatten(-1, (-1, c.width // c.heads))
            .transpose(-3, -2)
            .split([c.heads, c.kv_heads, c.kv_heads], -3)
        )
        ticks = torch.arange(offset, offset + length, device=x.device)
        angles = ticks[:, None] * self.freq
        q, k = self.rotate(q, angles), self.rotate(k, angles)
        if cache is not None:
            k = torch.cat([cache[0], k], -2)
            v = torch.cat([cache[1], v], -2)
        keys = torch.arange(
            offset + length - k.size(-2), offset + length, device=x.device
        )
        distance = ticks[:, None] - keys
        visible = (distance >= 0) & (distance < c.window)
        groups = c.heads // c.kv_heads
        attended = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(groups, -3),
            v.repeat_interleave(groups, -3),
            attn_mask=visible,
        )
        x = x + self.out(attended.transpose(-3, -2).reshape_as(x))
        # Clone slices so a short cache cannot retain a whole prompt's storage.
        keep = min(c.window - 1, k.size(-2))
        start = k.size(-2) - keep
        return x + self.ff(x), (
            k[..., start:, :].clone(memory_format=torch.contiguous_format),
            v[..., start:, :].clone(memory_format=torch.contiguous_format),
        )


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        w, d = c.width, c.embedding
        self.codes = nn.Embedding(c.books * (c.vocab + 2), d)
        self.register_buffer(
            "book_offsets", torch.arange(c.books) * (c.vocab + 2), persistent=False
        )
        self.input = nn.Linear(2 * d, w)
        self.dialogue = nn.GRU(2 * d, c.memory, batch_first=True)
        self.from_dialogue = nn.Linear(c.memory, w, bias=False)
        self.status = nn.Embedding(len(STATUS), w)
        self.pending = nn.Linear(4, w, bias=False)
        self.blocks = nn.ModuleList(TemporalBlock(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(w)
        self.text = TextEncoder(c)
        self.standing = CrossRead(w, d)
        self.evidence = CrossRead(w, d)
        self.directory = CrossRead(w, d)
        self.search_age = nn.Embedding(8, d)
        self.search_pointer = nn.Linear(w, d)
        self.doc_pointer = nn.Linear(w, d)
        self.section_pointer = nn.Linear(w, d)
        self.action = nn.Linear(w, 3)
        self.from_pending_args = nn.Linear(2 * d, w, bias=False)
        self.query = QueryHead(w, d)
        self.voice = nn.Linear(w, 2)
        self.depth_start = nn.Linear(w, d)
        self.depth = nn.GRUCell(d, d)
        self.book_heads = nn.ModuleList(nn.Linear(d, c.vocab) for _ in range(c.books))

    def embed(self, codes):
        return self.codes(codes + self.book_offsets).sum(-2) / math.sqrt(self.c.books)

    def core(self, user, previous, status, pending, offset=0, cache=None):
        paired = torch.cat((self.embed(user), self.embed(previous)), -1)
        mem, layers = (None, [None] * self.c.layers) if cache is None else cache
        single = paired.ndim == 2
        dialogue, mem = self.dialogue(paired.unsqueeze(0) if single else paired, mem)
        x = (
            self.input(paired)
            + self.from_dialogue(dialogue[0] if single else dialogue)
            + self.status(status)
            + self.pending(pending)
        )
        next_layers = []
        for block, history in zip(self.blocks, layers, strict=True):
            x, kv = block(x, offset, history)
            next_layers.append(kv)
        return self.norm(x), (mem, next_layers)

    def directory_bank(self, context):
        keys, values, indices = [], [], []
        for i, t in enumerate(context.tables):
            if t is not None:
                age = context.scene.generation - context.scene.tables[i].generation
                keys.append(t.key + self.search_age.weight[age])
                values.append(t.value)
                indices.append(i)
        if not indices:
            return None, indices
        return Bank(torch.stack(keys), torch.stack(values), ()), indices

    def pending_arguments(self, vectors):
        if not any(v is not None for v in vectors):
            return None
        zero = self.text.tokens.weight.new_zeros(self.c.embedding)
        return torch.cat(
            [zero if v is None else v for v in vectors] + [zero] * (2 - len(vectors))
        )

    def branches(self, state, ctx, backpressure=False, pending_args=None):
        # Independent residuals use the same underlying audio query.
        standing = self.standing(state, ctx.standing)
        speech = standing
        if ctx.working is not None:
            speech = speech + self.evidence.delta(state, ctx.working)
        action = (
            standing
            if ctx.standing is ctx.role_only
            else self.standing(state, ctx.role_only)
        )
        if pending_args is not None:
            action = action + self.from_pending_args(pending_args)
        bank, indices = self.directory_bank(ctx)
        action = self.directory(action, bank)
        legal = torch.tensor(
            [True, not backpressure, bool(indices) and not backpressure],
            device=state.device,
        )
        return speech, action, self.action(action).masked_fill(~legal, float("-inf"))

    def read_choice(self, action, ctx, address=None, section=None):
        bank, indices = self.directory_bank(ctx)
        if not indices:
            raise ValueError("No eligible search")

        def select(project, keys):
            return (project(action) @ keys.T)[0] / math.sqrt(self.c.embedding)

        sparse = select(self.search_pointer, bank.k)
        search_logits = sparse.new_full((8,), float("-inf")).scatter(
            0, self.book_offsets.new_tensor(indices), sparse
        )
        sid = int(search_logits.argmax()) if address is None else address >> 5
        if sid not in indices:
            raise ValueError("Search unavailable at decision")
        t = ctx.tables[sid]
        docs = select(self.doc_pointer, t.doc_keys).masked_fill(~t.valid, float("-inf"))
        docs = F.pad(docs, (0, 32 - len(docs)), value=float("-inf"))
        doc = int(docs.argmax()) if address is None else address & 31
        if not bool(torch.isfinite(docs[doc])):
            raise ValueError("Document unavailable at decision")
        row = ctx.scene.tables[sid].rows[doc]
        sections = select(self.section_pointer, t.sections[doc])
        idx = int(sections.argmax()) if section is None else row.sections.index(section)
        return (sid << 5) | doc, row.sections[idx], (search_logits, docs, sections), idx

    def speech(self, state, targets=None):
        logits = decode_books(
            self.depth_start(state),
            self.codes,
            self.book_offsets,
            self.depth,
            self.book_heads,
            targets,
        )
        return self.voice(state), logits


def decode_books(depth, codes, offsets, recurrent, heads, targets=None):
    """Predict Mimi books in order, conditioning each on the preceding book."""
    logits = []
    for i, head in enumerate(heads):
        pred = head(depth)
        logits.append(pred)
        if i + 1 < len(heads):
            token = pred.argmax(-1) if targets is None else targets[:, i]
            depth = recurrent(codes(token + offsets[i]), depth)
    return torch.stack(logits, 1)
