"""One causal audio clock, two bounded background tool jobs, epoch-scoped evidence."""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from experiments.phase_a.tool_replay.code.run import lookup

from .model import FRAME, IDS, WINDOW, Policy, features


def load(path):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if ckpt.get("format") in (
        "neural-speech-v1",
        "context-listener-v1",
        "repair-listener-v1",
    ):
        from experiments.phase_b.neural_speech.code.model import NeuralSpeechPolicy

        policy = NeuralSpeechPolicy
        if ckpt["format"] == "context-listener-v1":
            from experiments.phase_b.correction_listener.code.model import ContextPolicy

            policy = ContextPolicy
        elif ckpt["format"] == "repair-listener-v1":
            from experiments.phase_b.correction_listener.code.model import RepairPolicy

            policy = RepairPolicy
        model = policy(
            ckpt["unit_count"],
            ckpt["segments"],
            ckpt["hours"],
            ckpt["minutes"],
            len(ckpt["phone_names"]),
            ckpt["phone_schedule"],
            ckpt["phone_progress"],
        )
    elif ckpt.get("format") in ("composed-times-v1", "utterance-memory-v1"):
        from experiments.phase_b.composed_times.code.model import TimePolicy

        policy = TimePolicy
        if ckpt["format"] == "utterance-memory-v1":
            from experiments.phase_b.utterance_memory.code.model import UtterancePolicy

            policy = UtterancePolicy
        model = policy(
            len(ckpt["bank"]), ckpt["segments"], ckpt["hours"], ckpt["minutes"]
        )
    elif "format" not in ckpt:
        model = Policy(len(ckpt["bank"]))
    else:
        raise ValueError(f"Unsupported checkpoint format: {ckpt['format']}")
    model.eval().requires_grad_(False)
    model.load_state_dict(ckpt["weights"])
    if "gate_support" in ckpt:
        model.command_refs, model.negative_refs, model.minimum_margin = ckpt[
            "gate_support"
        ]
    return model, ckpt.get("bank"), ckpt["paths"]


@dataclass
class Evidence:
    source: str
    version: int
    epoch: int
    expires: int
    hidden: torch.Tensor
    padding: torch.Tensor


class Session:
    def __init__(self, model, bank, pack, delay=None, tools=True):
        self.model, self.bank, self.pack = model, bank, pack
        self.renderer = model.make_renderer() if bank is None else None
        self.delay = delay or (lambda epoch, op: 0.08)
        self.tools = tools
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tool")
        self.jobs = {}
        self.memory = deque(maxlen=2)
        self.empty = model.evidence(model.tokenize("")[None])
        self.acoustic = torch.zeros(1, WINDOW, 120)
        self.own = torch.zeros(1, WINDOW, dtype=torch.long)
        self.tick = self.epoch = self.previous = self.sequence = 0
        self.intent = getattr(model, "intent", None)
        self.intent_summary = None
        self.interrupted_reply = False
        self.intent_start = self.onset_tick = 0
        self.quiet = WINDOW
        self.seeking = self.finished = False
        self.events = []
        self.last_sample = 0

    def event(self, kind, **details):
        self.events.append(dict(tick=self.tick, epoch=self.epoch, kind=kind, **details))

    @torch.inference_mode()
    def encode_record(self, record):
        encoded = self.model.evidence(
            self.model.tokenize(" ".join(record["records"]))[None]
        )
        return record, encoded

    @torch.inference_mode()
    def lookup_job(self, state, epoch):
        ops = []
        index = self.model.query.decode(state, 1, range(len(IDS)))
        search = {
            "op": "SEARCH",
            "scope": self.pack["scope"],
            "query": f"shipment {IDS[index]} status",
            "filters": {"source_type": "tracking_record"},
            "limit": 1,
        }
        time.sleep(self.delay(epoch, "SEARCH"))
        hits = lookup(self.pack, search)
        ops.append(search)
        sources = {
            i: hit
            for hit in hits
            for i, code in enumerate(IDS)
            if hit["source_id"] == f"shipment_{code}"
        }
        if not sources:
            return ops, None
        index = self.model.query.decode(state, 2, list(sources))
        read = {
            "op": "READ",
            "source_id": sources[index]["source_id"],
            "section": "latest_events",
            "window": 1,
        }
        time.sleep(self.delay(epoch, "READ"))
        record = lookup(self.pack, read)
        ops.append(read)
        if record["version"] != sources[index]["version"]:
            return ops, None
        return ops, self.encode_record(record)

    def schedule(self, fn, *args):
        if len(self.jobs) >= 2:
            return False
        self.sequence += 1
        job = self.pool.submit(fn, *args)
        self.jobs[job] = (self.sequence, self.epoch)
        self.event("dispatch", request_id=self.sequence)
        return True

    def inject(self, record):
        """Trusted test harness supplies a READ-shaped record through the same encoder."""
        if not any(
            doc["source_id"] == record["source_id"]
            and doc["version"] == record["version"]
            for doc in self.pack["documents"]
        ):
            raise ValueError("unknown evidence source/version")
        if record["section"] != "latest_events" or len(record["records"]) != 1:
            raise ValueError("expected one current event")
        return self.schedule(lambda: ([], self.encode_record(record)))

    def collect(self):
        for job in list(self.jobs):
            if not job.done():
                continue
            request_id, epoch = self.jobs.pop(job)
            try:
                ops, result = job.result()
            except (ValueError, RuntimeError, KeyError, TimeoutError) as exc:
                self.event("tool_error", request_id=request_id, error=str(exc))
                continue
            if epoch != self.epoch:
                self.event(
                    "stale", request_id=request_id, issued_epoch=epoch, calls=ops
                )
            elif result is not None:
                record, encoded = result
                source, version = record["source_id"], record["version"]
                if any(
                    item.source == source and item.version > version
                    for item in self.memory
                ):
                    self.event("older_version", request_id=request_id, source=source)
                    continue
                self.memory = deque(
                    (item for item in self.memory if item.source != source), maxlen=2
                )
                self.memory.append(
                    Evidence(source, version, epoch, self.tick + 250, *encoded)
                )
                self.finished = False
                self.event("evidence", request_id=request_id, calls=ops, record=record)
            else:
                self.event("lookup_empty", request_id=request_id, calls=ops)
        while self.memory and self.memory[0].expires <= self.tick:
            self.memory.popleft()

    @torch.inference_mode()
    def step(self, pcm):
        self.tick += 1
        voiced = pcm.float().square().mean().sqrt().item() > 90
        previous = self.previous
        # A reply or dispatched action can begin after only two quiet ticks.
        # Renew its epoch immediately if the user resumes in that short gap.
        onset = voiced and (
            self.quiet >= 4
            or (self.quiet >= 2 and not self.seeking and self.epoch > 0)
            or bool(previous)
        )
        if onset:
            if not self.seeking or self.quiet >= 12 or previous:
                self.intent_summary = None
                self.intent_start = self.tick
                self.interrupted_reply = bool(previous)
            self.onset_tick = self.tick
            self.epoch += 1
            self.memory.clear()
            self.seeking, self.finished = True, False
            self.event("input_onset", previous_unit=previous)
        self.quiet = 0 if voiced else self.quiet + 1
        self.collect()
        self.acoustic = torch.cat([self.acoustic[:, 1:], features(pcm)[None, None]], 1)
        self.own = torch.cat([self.own[:, 1:], torch.tensor([[previous]])], 1)
        state = self.model.core(self.acoustic, self.own)
        duration = self.tick - self.intent_start + 1
        if self.intent is not None and voiced:
            self.intent_summary = self.intent.update(
                self.acoustic[:, -duration:], self.intent_summary
            )
        snapshot = None
        if self.seeking and 2 <= self.quiet <= 12:
            recent = self.acoustic[:, -(self.tick - self.onset_tick + 1) :]
            decide = self.model.tool_snapshot
            if self.interrupted_reply:
                decide = getattr(self.model, "repair_snapshot", decide)
            snapshot = decide(
                state, recent, self.intent_summary, duration - self.quiet, self.quiet
            )
        if snapshot is not None and (
            not self.tools
            or self.schedule(self.lookup_job, snapshot.detach().clone(), self.epoch)
        ):
            self.event("gate")
            self.seeking = False
        elif self.seeking and self.quiet == 13:
            self.event("no_dispatch")
        if self.memory:
            hidden = torch.cat([item.hidden for item in self.memory], 1)
            mask = torch.cat([item.padding for item in self.memory], 1)
        else:
            hidden, mask = self.empty
        logits = self.model.output(state, torch.tensor([previous]), hidden, mask)
        unit = int(logits.argmax())
        if self.quiet < 2 or self.finished:
            unit = 0
        output = (
            self.renderer(unit, state) if self.renderer is not None else self.bank[unit]
        )
        if onset and previous:
            # The previous frame has already been submitted. Fade its last sample to zero.
            output = torch.zeros(FRAME, dtype=torch.int16)
            output[:120] = torch.linspace(self.last_sample, 0, 120).short()
            self.event("barge_in", fade_samples=120)
        elif previous and not unit:
            self.finished = True
        self.previous = unit
        self.last_sample = int(output[-1])
        return output, unit

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
