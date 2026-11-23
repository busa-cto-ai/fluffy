"""Typed UTF-8 encoding, versioned tensor views and gated cross-attention."""

import math
from dataclasses import dataclass
from enum import IntEnum, auto

import torch
from torch import nn

from .context import Scene, bounded


class Mark(IntEnum):
    TITLE = 256
    PREVIEW = auto()
    ABSENT = auto()
    SECTION = auto()
    END = auto()
    TRUNCATED = auto()
    ROLE = auto()
    CONCEPT = auto()
    PIN = auto()
    EVIDENCE = auto()
    QUERY = auto()
    SOURCE = auto()


def field(marker, value, cap):
    if value is None:
        return [marker, Mark.ABSENT]
    raw = bounded(value, cap).encode()
    return [
        marker,
        *raw,
        *([Mark.TRUNCATED] if len(raw) != len(value.encode()) else []),
    ]


@dataclass(frozen=True)
class Bank:
    k: torch.Tensor
    v: torch.Tensor
    # Half-open row ranges, keyed by immutable source/version/section identity.
    ranges: tuple


class CrossRead(nn.Module):
    def __init__(self, width, d):
        super().__init__()
        self.q = nn.Linear(width, d)
        self.out = nn.Linear(d, width, bias=False)
        self.gate = nn.Linear(width, width)

    def delta(self, state, bank):
        logits = self.q(state) @ bank.k.T / math.sqrt(bank.k.size(-1))
        mix = logits.softmax(-1) @ bank.v
        return self.gate(state).sigmoid() * self.out(mix)

    def forward(self, state, bank):
        return state if bank is None else state + self.delta(state, bank)


@dataclass(frozen=True)
class EncodedTable:
    key: torch.Tensor
    value: torch.Tensor
    doc_keys: torch.Tensor
    valid: torch.Tensor
    sections: tuple


@dataclass(frozen=True)
class EncodedScene:
    scene: Scene
    standing: Bank | None
    role_only: Bank | None
    working: Bank | None
    tables: tuple

    def record_audio_stream(self, stream):
        # The publisher may evict these allocations before queued GPU reads finish.
        for bank in (self.standing, self.role_only, self.working):
            if bank is not None:
                bank.k.record_stream(stream)
                bank.v.record_stream(stream)
        for table in self.tables:
            if table is not None:
                table.key.record_stream(stream)
                table.value.record_stream(stream)


class TextEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.embedding
        self.tokens = nn.Embedding(1 + max(Mark), d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.passage_kv = nn.Linear(4 * d, 2 * d)
        self.role_kv = nn.Linear(d, 2 * d)
        self.doc_key = nn.Linear(d, d)
        self.section_key = nn.Linear(d, d)
        self.table_kv = nn.Linear(2 * d, 2 * d)

    def states(self, tokens):
        ids = torch.tensor(tokens, device=self.tokens.weight.device, dtype=torch.long)
        return self.gru(self.tokens(ids)[None])[0][0]

    def summary(self, tokens):
        states = self.states([*tokens, Mark.END])
        return (states[-1] + states.mean(0)) * 0.5

    def candidate(self, row):
        tokens = field(Mark.TITLE, row.title, 64) + field(
            Mark.PREVIEW, row.preview, 128
        )
        for section in row.sections:
            tokens += field(Mark.SECTION, section, 32)
        return self.summary(tokens)

    def passage(self, record, title, source, section, kind):
        raw = bounded(record.text, self.c.excerpt_bytes).encode()
        if not raw:
            raise ValueError("No passage bytes")
        truncated = record.truncated or len(record.text.encode()) > len(raw)
        prefix = [kind, Mark.TRUNCATED] if truncated else [kind]
        positions = self.states([*prefix, *raw])[len(prefix) :]
        features = torch.cat(
            (
                positions,
                title.expand_as(positions),
                source.expand_as(positions),
                section.expand_as(positions),
            ),
            -1,
        )
        return self.passage_kv(features).chunk(2, -1)


def pack(entries):
    if not entries:
        return None
    spans = []
    n = 0
    for identity, (k, v) in entries:
        if k.shape != v.shape or k.ndim != 2 or len(k) == 0:
            raise ValueError("Invalid evidence K/V")
        spans.append((identity, n, n + len(k)))
        n += len(k)
    return Bank(
        torch.cat([kv[0] for _, kv in entries]),
        torch.cat([kv[1] for _, kv in entries]),
        tuple(spans),
    )


class Publisher:
    """One per frozen inference session or differentiable training chunk, single writer.

    Evict anything the current scene no longer references. Cache keys include the
    neural inputs; runtime authorization and provenance stay on the scene.
    """

    def __init__(self, encoder):
        self.encoder = encoder
        self.cache = {}

    def encode(self, scene):
        e = self.encoder
        if len(scene.pins) > e.c.pins or len(scene.working) > e.c.records:
            raise ValueError("Context capacity exceeded")
        used = {}

        def cached(key, build):
            if key not in used:
                used[key] = self.cache[key] if key in self.cache else build()
            return used[key]

        def candidate(r):
            return cached(
                ("candidate", r.title, r.preview, r.sections), lambda: e.candidate(r)
            )

        def section(name):
            return cached(
                ("section", name), lambda: e.summary(field(Mark.SECTION, name, 32))
            )

        def source(name):
            return cached(
                ("source", name), lambda: e.summary(field(Mark.SOURCE, name, 64))
            )

        def passages(records, kind):
            return [
                (
                    p.identity,
                    cached(
                        (kind, p),
                        lambda p=p: e.passage(
                            p,
                            cached(
                                ("title", p.row.title),
                                lambda: e.summary(field(Mark.TITLE, p.row.title, 64)),
                            ),
                            source(p.row.source),
                            section(p.section),
                            kind,
                        ),
                    ),
                )
                for p in records
            ]

        role = scene.role

        def encode_role():
            if not role.instruction and not role.concepts:
                return None
            tokens = field(Mark.ROLE, role.instruction, e.c.role_bytes) + field(
                Mark.CONCEPT, role.concepts, e.c.role_bytes
            )
            return pack(
                [(("role", role.version), e.role_kv(e.states(tokens)).chunk(2, -1))]
            )

        role_bank = cached(("role", role), encode_role)
        # Register leaves even when the combined bank is reused.
        pins = passages(scene.pins, Mark.PIN)
        working = passages(scene.working, Mark.EVIDENCE)
        role_entries = (
            []
            if role_bank is None
            else [(role_bank.ranges[0][0], (role_bank.k, role_bank.v))]
        )
        standing = (
            cached(("standing", role, scene.pins), lambda: pack(role_entries + pins))
            if pins
            else role_bank
        )
        work_bank = cached(("working", scene.working), lambda: pack(working))

        tables = []
        for t in scene.tables:
            if t is None or not any(t.rows):
                tables.append(None)
                continue
            rows = [candidate(r) if r else None for r in t.rows]
            # Section keys preserve the order of the selected row's authorized labels.
            sections = tuple(
                cached(
                    ("sections", r.sections),
                    lambda r=r: e.section_key(
                        torch.stack([section(s) for s in r.sections])
                    ),
                )
                if r
                else None
                for r in t.rows
            )

            def encode_table(t=t, rows=rows, sections=sections):
                live = [v for v in rows if v is not None]
                pooled = torch.stack(live).mean(0)
                query = e.summary(field(Mark.QUERY, t.query, 256))
                k, v = e.table_kv(torch.cat((query, pooled))).chunk(2, -1)
                padded = torch.stack(
                    [r if r is not None else torch.zeros_like(pooled) for r in rows]
                )
                return EncodedTable(
                    k,
                    v,
                    e.doc_key(padded),
                    padded.new_tensor([r is not None for r in rows], dtype=torch.bool),
                    sections,
                )

            tables.append(cached(("table", t), encode_table))
        self.cache = used
        return EncodedScene(scene, standing, role_bank, work_bank, tuple(tables))
