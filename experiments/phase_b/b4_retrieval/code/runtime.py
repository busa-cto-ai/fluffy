"""Single-writer tick-boundary publication. Workers own snapshots and never mutate the ledger."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import torch

from src.context import Ledger, Pack, Role, resolve

from .policy import ROOT, load_catalog

PROFILES = (
    "standard",
    "reversed",
    "shuffled",
    "alternate",
    "relabeled",
    "archive-only",
    "empty",
    "confirmation",
    "reserved",
)


def catalog(profile):
    if profile not in PROFILES:
        raise ValueError("Unknown handbook")
    if profile in {"confirmation", "reserved"}:
        return Pack(json.loads((ROOT / "data" / f"{profile}.json").read_text()))
    raw = load_catalog()
    docs = raw["documents"]
    if profile == "alternate":
        # Counterfactual source versions. Candidate descriptions remain identical.
        for current, archive in zip(docs[::2], docs[1::2], strict=True):
            current["sections"], archive["sections"] = (
                archive["sections"],
                current["sections"],
            )
            current["version"] += 1
            archive["version"] += 1
    elif profile == "relabeled":
        for a, b in zip(docs[::2], docs[1::2], strict=True):
            a["preview"], b["preview"] = b["preview"], a["preview"]
            a["version"] += 1
            b["version"] += 1
    elif profile == "archive-only":
        raw["documents"] = docs[1::2]
    elif profile == "empty":
        raw["documents"] = []
    return Pack(raw)


GUIDED_PROFILES = ("standard", "alternate", "empty")


def guided_catalog(profile):
    if profile not in GUIDED_PROFILES:
        raise ValueError("Unknown demo handbook")
    pack = catalog(profile)
    # These three current documents retain their source identities across editions.
    documents = [d for d in pack.docs.values() if d["id"] in {"h17", "d93", "x74"}]
    return Pack({"scope": pack.scope, "documents": documents})


class Retrieval:
    def __init__(self, engine, profile="standard", *, catalog_fn=catalog):
        self.engine = engine
        self.profile = profile
        self.ledger = Ledger(
            catalog_fn(profile), SimpleNamespace(records=2), Role(1, "", "")
        )
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fluffy-tool"
        )
        self.future = None
        self.stage = None
        self.req = None
        self.bank = None
        self.command = None

    def close(self, *, wait=True):
        self.worker.shutdown(wait=wait, cancel_futures=True)

    def new_turn(self, interrupted):
        events = []
        if self.future:
            self.future.cancel()
            events.append(
                {
                    "kind": "superseded",
                    "stage": self.stage,
                    "request": self.req.id,
                    "revision": self.req.revision,
                }
            )
        if self.future or interrupted:
            self.ledger.revise()
        else:
            self.ledger.scene = replace(self.ledger.scene, working=())
        self.future = None
        self.bank = None
        return events

    def submit(self, stage, fn, *args):
        self.stage = stage
        self.future = self.worker.submit(torch.inference_mode()(fn), *args)

    def search(self, state, pack, tick):
        query, _ = self.engine.policy.decoder(state, cap=32)
        rows = pack.search(query, 4, tick + 256)
        if self.profile == "reversed":
            rows = tuple(reversed(rows))
        elif self.profile == "shuffled":
            rows = tuple(
                sorted(
                    rows,
                    key=lambda row: hashlib.sha256(
                        f"panel-151/{query}/{row.source}".encode()
                    ).digest(),
                )
            )
        return {"query": query, "limit": 4}, rows

    def start(self, state, tick):
        self.state = state.detach().clone()
        self.started = tick
        self.req = self.ledger.issue(1, tick, self.ledger.scene)
        self.submit("search", self.search, self.state, self.ledger.pack, tick)
        return self.event("lookup")

    def event(self, kind, **data):
        return dict(kind=kind, request=self.req.id, revision=self.req.revision, **data)

    def poll(self, tick):
        self.ledger.refresh(tick)
        if self.future is None:
            return []
        if tick - self.started > 40:
            self.future.cancel()
            self.future = None
            self.ledger.complete(self.req, {}, None, tick, failure="timeout")
            return [self.event("tool_failure", reason="timeout")]
        if not self.future.done():
            return []
        future, self.future = self.future, None
        try:
            result = future.result()
            return self.advance(result, tick)
        except (OSError, ValueError, RuntimeError) as exc:
            self.ledger.complete(self.req, {}, None, tick, failure="failure")
            return [self.event("tool_failure", reason=str(exc))]

    def advance(self, result, tick):
        ledger = self.ledger
        if self.stage == "search":
            command, rows = result
            if not ledger.complete(self.req, command, rows, tick):
                raise ValueError("SEARCH was superseded")
            table = ledger.scene.tables[self.req.generation % 8]
            events = [
                self.event(
                    "search",
                    **command,
                    scope=ledger.pack.scope,
                    search_id=self.req.generation % 8,
                    candidates=[
                        {
                            "source": r.source,
                            "version": r.version,
                            "title": r.title,
                            "preview": r.preview,
                        }
                        for r in table.rows
                    ],
                )
            ]
            if table.rows:
                self.submit(
                    "select",
                    self.engine.policy.choose,
                    self.state,
                    self.engine.reader.encoder,
                    table.rows,
                )
            else:
                events.append(self.event("no_read", reason="empty"))
            return events
        if self.stage == "select":
            if result is None:
                return [self.event("no_read", reason="no relevant description")]
            scene = ledger.scene
            address = ((self.req.generation % 8) << 5) | result
            section = "entry"
            row = resolve(scene, address, section)
            self.command = {"address": address, "section": section}
            self.req = ledger.issue(2, tick, scene)
            self.submit("read", ledger.pack.read, row, section, tick, 256)
            return [
                self.event(
                    "read",
                    **self.command,
                    search_id=address >> 5,
                    doc_slot=address & 31,
                    source=row.source,
                    version=row.version,
                )
            ]
        if self.stage == "read":
            if not ledger.complete(self.req, self.command, result, tick):
                raise PermissionError("READ failed current authorization")
            self.record = result
            self.submit("encode", self.engine.reader.bank, [result])
            return [
                self.event(
                    "accepted",
                    source=result.row.source,
                    version=result.row.version,
                    section=result.section,
                    text=result.text,
                )
            ]
        if not ledger.pack.allows(self.record.row, tick):
            raise PermissionError("Source became unavailable during encoding")
        self.bank = result
        return [
            self.event(
                "evidence_ready",
                source=self.record.row.source,
                version=self.record.row.version,
                rows=len(result.k),
            )
        ]
