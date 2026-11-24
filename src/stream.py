"""Per-session speech clock, two read-only workers and a coalescing K/V publisher."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from queue import Empty, SimpleQueue

import torch

from .context import STATUS, Ledger, Role, resolve, visible_status
from .text import EncodedScene, Mark, Publisher, field


def background(device, ready, fn, *args):
    # A worker's Python future becomes visible only after its device writes complete.
    stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    with torch.inference_mode(), torch.cuda.stream(stream) if stream else nullcontext():
        if ready is not None:
            stream.wait_event(ready)
        try:
            return fn(*args)
        finally:
            if stream:
                stream.synchronize()


def usable(encoded, current):
    """Conservative fallback during a refresh. Never read stale/revoked tensor rows."""
    old = encoded.scene
    if old is current:
        return encoded
    role_ok = old.role == current.role
    pins_ok = role_ok and all(p in current.pins for p in old.pins)
    work_ok = old.revision == current.revision and all(
        p in current.working for p in old.working
    )
    tables = tuple(
        t if old.revision == current.revision and t == now else None
        for t, now in zip(old.tables, current.tables, strict=True)
    )
    observed = replace(
        current,
        role=current.role if role_ok else Role(current.role.version, "", ""),
        pins=old.pins if pins_ok else (),
        working=old.working if work_ok else (),
        tables=tables,
    )
    return EncodedScene(
        observed,
        encoded.standing if pins_ok else encoded.role_only if role_ok else None,
        encoded.role_only if role_ok else None,
        encoded.working if work_ok else None,
        tuple(
            t if raw else None for t, raw in zip(encoded.tables, tables, strict=True)
        ),
    )


def command_descriptor(cmd):
    if cmd["op"] == "SEARCH":
        return field(Mark.QUERY, cmd["query"], 256)
    return [Mark.SECTION, cmd["address"], *field(Mark.SECTION, cmd["section"], 32)]


def pending_features(pending, tick):
    """Two request slots, op/2 and log-normalized age per slot; oldest first."""
    import math

    x = []
    for req in pending:
        x.extend(
            (req.op / 2, math.log1p(min(1024, tick - req.tick)) / math.log1p(1024))
        )
    return x + [0.0] * (4 - len(x))


class Stream:
    def __init__(self, model, pack, role, ttl=128, execute=None, clock_events=False):
        if ttl < 1:
            raise ValueError("TTL must be positive")
        self.model, self.ttl = model, ttl
        self.device = model.book_offsets.device
        self.ledger = Ledger(pack, model.c, role)
        self.publisher = Publisher(model.text)
        with torch.inference_mode():
            self.encoded = self.publisher.encode(self.ledger.scene)
        self.encoder_ready = (
            torch.cuda.current_stream(self.device).record_event()
            if self.device.type == "cuda"
            else None
        )
        self.pack_worker = ThreadPoolExecutor(1)
        self.jobs = ThreadPoolExecutor(2)
        self.packing = None
        self.futures = {}
        self.decoded = SimpleQueue()
        self.descriptors = {}
        self.execute = execute or self.execute_local
        self.tick = 0
        self.cache = None
        self.previous = model.book_offsets.new_full(
            (1, model.c.books), model.c.vocab + 1
        )
        self.last = None
        self.clock_events = clock_events
        self.generations_published = 0

    @staticmethod
    def validate_command(pack, cmd, req):
        if req.op == 1:
            if (
                set(cmd) != {"op", "scope", "query", "filters", "limit"}
                or cmd["op"] != "SEARCH"
            ):
                raise ValueError("Malformed SEARCH")
            if cmd["scope"] != pack.scope or cmd["filters"] != {}:
                raise PermissionError("Invalid search scope or filter")
            pack.validate_query(cmd["query"], cmd["limit"])
        else:
            if (
                set(cmd) != {"op", "address", "section", "window"}
                or cmd["op"] != "READ"
                or type(cmd["window"]) is not int
                or cmd["window"] != 1
            ):
                raise ValueError("Malformed READ")
            row = resolve(req.scene, cmd["address"], cmd["section"])
            if not pack.allows(row, req.tick):
                raise PermissionError("Stale READ binding")

    @staticmethod
    def execute_local(pack, cmd, req, now, ttl, byte_limit):
        Stream.validate_command(pack, cmd, req)
        if req.op == 1:
            return pack.search(cmd["query"], cmd["limit"], now + ttl)
        row = resolve(req.scene, cmd["address"], cmd["section"])
        return pack.read(row, cmd["section"], now, byte_limit)

    def _worker(self, req, action, ctx, pack, forced):
        if forced is not None:
            cmd = forced
        elif req.op == 1:
            q, _ = self.model.query(action)
            cmd = {
                "op": "SEARCH",
                "scope": pack.scope,
                "query": q,
                "filters": {},
                "limit": 4,
            }
        else:
            addr, sec, _, _ = self.model.read_choice(action, ctx)
            cmd = {"op": "READ", "address": addr, "section": sec, "window": 1}
        self.validate_command(pack, cmd, req)
        tokens = command_descriptor(cmd)
        args = self.model.text.summary(tokens)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self.decoded.put((req.id, tokens, args))
        return cmd, self.execute(
            pack, cmd, req, req.tick, self.ttl, self.model.c.excerpt_bytes
        )

    def _collect(self):
        while True:
            try:
                rid, tokens, vec = self.decoded.get_nowait()
            except Empty:
                break
            if rid in self.ledger.pending:
                self.descriptors[rid] = (tokens, vec)
        for future, req in list(self.futures.items()):
            if not future.done():
                continue
            del self.futures[future]
            self.descriptors.pop(req.id, None)
            try:
                cmd, result = future.result()
            except (ValueError, PermissionError, TimeoutError, OSError) as exc:
                failure = (
                    "denied"
                    if isinstance(exc, PermissionError)
                    else "timeout"
                    if isinstance(exc, TimeoutError)
                    else "failure"
                    if isinstance(exc, OSError)
                    else "malformed"
                )
                self.ledger.complete(req, None, None, self.tick, failure)
            else:
                self.ledger.complete(req, cmd, result, self.tick)

    def _context(self):
        scene = self.ledger.refresh(self.tick)
        if self.packing is not None and self.packing.done():
            self.encoded = self.packing.result()
            self.generations_published += 1
            self.packing = None
        if self.packing is None and self.encoded.scene is not scene:
            self.packing = self.pack_worker.submit(
                background,
                self.device,
                self.encoder_ready,
                self.publisher.encode,
                scene,
            )
        return usable(self.encoded, scene)

    @torch.inference_mode()
    def step(self, user, revision=False, *, command=None, dispatch=True):
        if (
            user.shape not in ((self.model.c.books,), (1, self.model.c.books))
            or user.dtype not in (torch.int16, torch.int32, torch.int64)
            or user.device != self.device
        ):
            raise ValueError(
                "Expected a single integer codec frame on the model device"
            )
        user = user.long()
        torch._assert_async(
            ((user >= 0) & (user < self.model.c.vocab)).all(), "Invalid user code"
        )
        if revision:
            self.ledger.revise()
            self.descriptors.clear()
        self._collect()
        ctx = self._context()
        model = self.model
        busy = len(self.futures) >= 2
        status = STATUS.index(
            visible_status(self.ledger.status, self.ledger.scene, ctx.scene)
        )
        requests = list(self.ledger.pending.values())
        pending = pending_features(requests, self.tick)
        args = [self.descriptors.get(r.id, (None, None)) for r in requests]
        if self.device.type == "cuda":
            consumer = torch.cuda.current_stream(self.device)
            ctx.record_audio_stream(consumer)
            for _, vec in args:
                if vec is not None:
                    vec.record_stream(consumer)
        arg_vec = model.pending_arguments([v for _, v in args])
        state, self.cache = model.core(
            user.reshape(1, model.c.books),
            self.previous,
            user.new_tensor([status]),
            model.input.weight.new_tensor([pending]),
            self.tick,
            self.cache,
        )
        speech, action, op_logits = model.branches(state, ctx, busy, arg_vec)
        voice, books = model.speech(speech)
        codes = books.argmax(-1)
        active = not revision and bool(voice.argmax(-1).item())
        self.previous = codes if active else torch.full_like(codes, model.c.vocab)
        if self.clock_events:
            self.last = (
                ctx.scene,
                status,
                pending,
                [t for t, _ in args],
                busy,
                speech,
                action,
                op_logits,
                voice,
                books,
            )
        op = (
            int(op_logits.argmax(-1))
            if command is None
            else ("NONE", "SEARCH", "READ").index(command["op"])
        )
        if busy:
            self.ledger.status = "backpressure"
        if dispatch and op and not busy:
            if not torch.isfinite(op_logits[0, op]):
                raise ValueError("Forced command masked at decision cutoff")
            req = self.ledger.issue(op, self.tick, ctx.scene)
            ready = (
                torch.cuda.current_stream(self.device).record_event()
                if self.device.type == "cuda"
                else None
            )
            f = self.jobs.submit(
                background,
                self.device,
                ready,
                self._worker,
                req,
                action.detach(),
                ctx,
                self.ledger.pack,
                command,
            )
            self.futures[f] = req
        self.tick += 1
        return codes, active, state

    def close(self):
        self.jobs.shutdown(wait=True, cancel_futures=True)
        self.pack_worker.shutdown(wait=True, cancel_futures=True)
