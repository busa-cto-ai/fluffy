"""One codec-frame clock and an independent read-only fixture worker per session."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch

from experiments.phase_a.tool_replay.code.run import lookup
from experiments.phase_b.owned_duplex.code.model import IDS

from .trajectory import OPS, SOURCES, View


class Stream:
    def __init__(self, model, pack, execute=lookup, ttl=128):
        self.model, self.pack, self.execute, self.ttl = model, pack, execute, ttl
        self.view = View(model.c.records, model.c.excerpt_bytes)
        self.tick = self.sequence = 0
        self.cache = None
        self.previous = model.book_offsets.new_full(
            (1, model.c.books), model.c.vocab + 1
        )
        self.jobs = {}
        self.encoded = {}
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.events = deque(maxlen=256)

    @torch.inference_mode()
    def worker(self, state, op, hits):
        args = self.model.arguments(state, state.new_tensor([op], dtype=torch.long))[0]
        if op == 1:
            code = IDS[int(args.argmax())]
            result = self.execute(
                self.pack,
                {
                    "op": "SEARCH",
                    "scope": self.pack["scope"],
                    "query": f"shipment {code} status",
                    "filters": {"source_type": "tracking_record"},
                    "limit": 1,
                },
            )
            return {
                "kind": "hits",
                "hits": {h["source_id"]: h["version"] for h in result},
            }, None
        allowed = [SOURCES.index(s) for s in hits]
        source = SOURCES[allowed[int(args[allowed].argmax())]]
        result = self.execute(
            self.pack,
            {
                "op": "READ",
                "source_id": source,
                "section": "latest_events",
                "window": 1,
            },
        )
        if result["source_id"] != source or result["version"] != hits[source]:
            raise ValueError("Read no longer matches authorized search handle")
        text = (
            " ".join(result["records"])
            .encode("utf-8")[: self.model.c.excerpt_bytes]
            .decode("utf-8", errors="ignore")
        )
        return {
            "kind": "evidence",
            "source": source,
            "version": result["version"],
            "text": text,
        }, self.model.encode_record(text, source)

    def launch(self, state, op):
        if len(self.jobs) >= 2 or (op == 2 and not self.view.hits):
            return False
        self.sequence += 1
        tag = {"epoch": self.view.epoch, "id": self.sequence}
        hits = dict(self.view.hits)
        self.view.apply(dict(tag, kind="issued", op=OPS[op]), self.tick)
        self.jobs[self.pool.submit(self.worker, state.detach().clone(), op, hits)] = tag
        return True

    def collect(self):
        for future in tuple(self.jobs):
            if not future.done():
                continue
            tag = self.jobs.pop(future)
            if tag["epoch"] != self.view.epoch:
                self.events.append(dict(tag, tick=self.tick, kind="stale"))
                continue
            try:
                result, kv = future.result()
            except (ValueError, KeyError, RuntimeError, TimeoutError) as exc:
                result, kv = {"kind": "failure", "error": str(exc)}, None
            event = dict(result, **tag, tick=self.tick)
            if kv is not None:
                event["expires"] = self.tick + self.ttl
            self.view.apply(event, self.tick)
            if kv is not None and self.view.status == 3:
                self.encoded[self.view.records[event["source"]]] = kv
            self.events.append(event)

    @torch.inference_mode()
    def step(self, user, revision=None, *, dispatch=True):
        if revision is not None:
            self.view.apply({"kind": "revision", "epoch": revision}, self.tick)
        self.collect()
        status, hits, records = self.view.at(self.tick)
        self.encoded = {r: self.encoded[r] for r in records}
        handles = user.new_tensor([hits], dtype=torch.bool)
        state, self.cache = self.model.core(
            user.view(1, -1),
            self.previous,
            user.new_tensor([status]),
            handles,
            self.tick,
            self.cache,
        )
        speech = self.model.read(state, list(self.encoded.values()))
        voice, books = self.model.speech(speech)
        codes = books.argmax(-1)
        active = revision is None and bool(voice.argmax(-1).item())
        self.previous = codes if active else torch.full_like(codes, self.model.c.vocab)
        op = int(self.model.operations(state, handles).argmax(-1).item())
        if dispatch and op and self.launch(state, op):
            self.events.append(
                {
                    "tick": self.tick,
                    "kind": "launch",
                    "op": OPS[op],
                    "id": self.sequence,
                    "epoch": self.view.epoch,
                }
            )
        self.tick += 1
        return codes, active, state

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
