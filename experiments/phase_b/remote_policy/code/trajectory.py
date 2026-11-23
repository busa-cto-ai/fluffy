"""Tick-indexed tool observations and targets. One state owner per dialogue."""

from dataclasses import dataclass

import torch

from experiments.phase_b.owned_duplex.code.model import IDS

OPS = ("NONE", "SEARCH", "READ")
SOURCES = tuple("shipment_" + s for s in IDS)


@dataclass(frozen=True)
class Record:
    source: str
    version: int
    text: str
    expires: int


class View:
    def __init__(self, capacity, excerpt_bytes=96):
        self.excerpt_bytes = excerpt_bytes
        self.capacity = capacity
        self.epoch = 0
        self.pending = {}
        self.hits = {}
        self.records = {}
        self.status = 0

    def apply(self, event, tick):
        kind = event["kind"]
        epoch = event["epoch"]
        if kind == "revision":
            if epoch <= self.epoch:
                raise ValueError("Revisions must increase")
            self.epoch = epoch
            self.pending.clear()
            self.hits.clear()
            self.records.clear()
            self.status = 5
            return
        if epoch != self.epoch:
            return
        rid = event["id"]
        if kind == "issued":
            op = event["op"]
            if op not in OPS[1:] or rid in self.pending or len(self.pending) >= 2:
                raise ValueError("Invalid request or too many in flight")
            source = event.get("source")
            if op == "READ" and (
                not self.hits or (source is not None and source not in self.hits)
            ):
                raise ValueError("READ requires a returned source")
            self.pending[rid] = (
                op,
                dict(self.hits) if source is None else {source: self.hits[source]},
            )
            self.status = 1
            return
        if rid not in self.pending:
            return  # Duplicate, timed-out or unknown completion.
        op, allowed = self.pending.pop(rid)
        if kind == "failure":
            self.status = 4
        elif kind == "hits" and op == "SEARCH":
            if any(
                s not in SOURCES or type(v) is not int or v < 0
                for s, v in event["hits"].items()
            ):
                raise ValueError("Source outside fixture pack")
            for source, version in event["hits"].items():
                self.hits[source] = max(version, self.hits.get(source, version))
            self.status = 2
        elif kind == "evidence" and op == "READ":
            source = event["source"]
            version = event["version"]
            if (
                source not in allowed
                or type(version) is not int
                or allowed[source] != version
                or self.hits.get(source) != version
                or event["expires"] <= tick
            ):
                self.status = 4
                return
            text = (
                event["text"]
                .encode("utf-8")[: self.excerpt_bytes]
                .decode("utf-8", errors="ignore")
            )
            if not text:
                self.status = 4
                return
            rec = Record(source, version, text, event["expires"])
            self.records.pop(source, None)
            self.records[source] = rec
            if len(self.records) > self.capacity:
                del self.records[next(iter(self.records))]
            self.status = 3
        else:
            raise ValueError("Completion incompatible with issued operation")

    def at(self, tick):
        self.records = {
            s: r
            for s, r in self.records.items()
            if r.expires > tick and self.hits.get(s) == r.version
        }
        if self.status == 3 and not self.records:
            self.status = 0
        return (
            (1 if self.pending else self.status),
            [s in self.hits for s in SOURCES],
            tuple(self.records.values()),
        )


def compile_session(sample, c):
    user = sample["user"].long()
    assistant = sample["assistant"].long()
    active = sample["active"].long()
    n = len(user)
    if (
        n == 0
        or user.shape != (n, c.books)
        or assistant.shape != user.shape
        or active.shape != (n,)
    ):
        raise ValueError(
            "Expected aligned user/assistant [ticks, books] and active [ticks]"
        )
    if any(
        bool((x < 0).any() or (x >= c.vocab).any()) for x in (user, assistant)
    ) or not bool(((active == 0) | (active == 1)).all()):
        raise ValueError("Invalid audio code or speech label")
    committed = torch.where(active[:, None].bool(), assistant, c.vocab)
    previous = torch.cat([torch.full_like(assistant[:1], c.vocab + 1), committed[:-1]])
    events = {}
    for e in sample["events"]:
        tick = e["tick"]
        if type(tick) is not int or not 0 <= tick < n:
            raise ValueError("Observation outside session")
        events.setdefault(tick, []).append(e)
    ops = torch.zeros(n, dtype=torch.long)
    args = torch.full((n,), -100, dtype=torch.long)
    labels_by_id = {}
    label_epochs = {}
    for act in sample["actions"]:
        t = act["tick"]
        key = (act["epoch"], act["id"])
        if (
            type(t) is not int
            or not 0 <= t < n
            or ops[t] != 0
            or act["op"] not in OPS[1:]
            or key in labels_by_id
        ):
            raise ValueError("Invalid or duplicate action target")
        labels_by_id[key] = act
        label_epochs[t] = act["epoch"]
        ops[t] = OPS.index(act["op"])
        args[t] = IDS.index(act["argument"])
    status, handles, spans = [], [], []
    view = View(c.records, c.excerpt_bytes)
    for t in range(n):
        for e in sorted(events.get(t, ()), key=lambda e: e["kind"] != "revision"):
            if e["kind"] == "issued":
                label = labels_by_id.pop((e["epoch"], e["id"]), None)
                if label is None or label["tick"] >= t or label["op"] != e["op"]:
                    raise ValueError(
                        "An issued status must follow its labeled decision"
                    )
                if (
                    e["op"] == "READ"
                    and e.get("source") != "shipment_" + label["argument"]
                ):
                    raise ValueError(
                        "Issued READ disagrees with its supervised argument"
                    )
            view.apply(e, t)
        s, h, docs = view.at(t)
        if t in label_epochs and label_epochs[t] != view.epoch:
            raise ValueError("Action label belongs to an obsolete revision")
        if ops[t] == 2 and not h[args[t]]:
            raise ValueError("READ target is invisible at its prediction tick")
        status.append(s)
        handles.append(h)
        if not spans or spans[-1][2] != docs:
            spans.append([t, t + 1, docs])
        else:
            spans[-1][1] = t + 1
    return {
        "user": user,
        "previous": previous,
        "assistant": assistant,
        "active": active,
        "op": ops,
        "arg": args,
        "status": torch.tensor(status),
        "handles": torch.tensor(handles),
        "spans": spans,
    }


def read_spans(model, state, spans):
    encoded = {}
    speech = []
    for a, b, records in spans:
        for rec in records:
            if rec not in encoded:
                encoded[rec] = model.encode_record(rec.text, rec.source)
        speech.append(model.read(state[a:b], [encoded[r] for r in records]))
    return torch.cat(speech)


def forward_session(model, batch, offset=0, cache=None, return_cache=False):
    state, cache = model.core(
        batch["user"],
        batch["previous"],
        batch["status"],
        batch["handles"],
        offset,
        cache,
    )
    speech = read_spans(model, state, batch["spans"])
    voice, books = model.speech(speech, batch["assistant"])
    operations = model.operations(state, batch["handles"])
    args = model.arguments(state, batch["op"])
    args = args.masked_fill(
        batch["op"].eq(2)[:, None] & ~batch["handles"], torch.finfo(args.dtype).min
    )
    outputs = (voice, books, operations, args)
    return (outputs, cache) if return_cache else outputs
