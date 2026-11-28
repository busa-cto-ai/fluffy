"""Duplex Mimi input/output with asynchronous version-bound retrieval and an extractive reader."""

import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from experiments.phase_b.b2_duplex.code.session import Session as DuplexSession
from src.admission import file_hash
from src.codec import MimiCodec
from src.context import Ledger, Role

from .callers import AcousticPolicy
from .corpus import DAYS, FIELDS, SERVICES
from .evidence import SpanPolicy, TextWorker
from .retrieval import Tools
from .turn_completion import CompletionGate
from .voice import CODEC, Speaker
from .voice_text import UNKNOWN, reply


class Receptionist:
    whole_schedule_voice = False
    normalize_clock_spans = False

    def __init__(
        self,
        listener,
        retrieval,
        reader,
        voice=None,
        device="cuda",
        *,
        reader_query="soft",
        assets=None,
        completion=None,
    ):
        if reader_query not in ("soft", "top1"):
            raise ValueError(f"Unknown reader query mode: {reader_query}")
        self.reader_query = reader_query
        self.device = device
        codec_weights = CODEC if assets is None else assets / "mimi.safetensors"
        self.input = MimiCodec(device, weights=codec_weights)
        self.listener = (
            AcousticPolicy.from_weights(
                torch.load(listener, weights_only=True, map_location="cpu")
            )
            .eval()
            .to(device)
        )
        self.completion = (
            CompletionGate.load(completion, listener, device) if completion else None
        )
        bundle = torch.load(reader, weights_only=True, map_location="cpu")
        self.normalize_clock_spans = bundle.get("normalize_clock_spans", False)
        reader_dir = (
            None
            if assets is None
            else assets / ("bert" if bundle["encoder"] == "tiny" else "modernbert")
        )
        self.text = TextWorker(bundle["encoder"], device, directory=reader_dir)
        self.reader = SpanPolicy.from_bundle(bundle).eval().to(device)
        self.tools = Tools(
            retrieval, directory=None if assets is None else assets / "bert"
        )
        self.speaker = (
            Speaker(voice, device, codec_weights=codec_weights)
            if voice is not None
            else None
        )
        self.listener_hash = file_hash(listener)
        self.checkpoints = {
            "listener": self.listener_hash,
            "reader": file_hash(reader),
            "retrieval": file_hash(retrieval),
        }
        if voice is not None:
            self.checkpoints["voice"] = file_hash(voice)
        if completion:
            self.checkpoints["completion"] = file_hash(completion)

    @torch.inference_mode()
    def slots(self, seq):
        lengths = torch.tensor([seq.size(1)], device=self.device)
        if getattr(type(self.reader), "requires_acoustic_states", False):
            logits, states = self.listener.analyze(seq, lengths)
            return [p.softmax(-1) for p in logits] + [states]
        return [p.softmax(-1) for p in self.listener(seq, lengths)]

    @torch.inference_mode()
    def ground(self, pack, slots, tick=0):
        site, day, field = slots[:3]
        selection = int(field.argmax())
        combined = selection == len(FIELDS)
        requested = (0, 1) if combined else (selection,)
        passage, trace = self.tools.lookup(pack, site, tick)
        start = time.perf_counter()
        spans = {i: None for i in requested}
        if passage is not None:
            x, g, offsets = self.text.encode(
                passage.text, title=passage.row.title, section=passage.section
            )
            bank = self.reader.publish(
                x.float().to(self.device)[None], g.to(self.device)[None]
            )
            if len(slots) == 4:
                self.reader.bind_speech(bank, slots[3])
            reader_day = day
            if self.reader_query == "top1":
                # The span head was trained on categorical day and field requests.
                # Recover those inputs entirely from the streaming listener.
                reader_day = torch.zeros_like(day).scatter_(
                    1, day.argmax(1, keepdim=True), 1
                )
            for i in requested:
                if combined or self.reader_query == "top1":
                    reader_field = field.new_zeros((1, len(FIELDS)))
                    reader_field[:, i] = 1
                else:
                    reader_field = field[:, : len(FIELDS)]
                    if field.size(1) > len(FIELDS):
                        reader_field = reader_field / reader_field.sum(1, keepdim=True)
                spans[i] = self.reader.extract(
                    bank,
                    reader_day[:, None],
                    reader_field[:, None],
                    passage.text,
                    offsets,
                )
        trace.update(
            reader_query=self.reader_query,
            field="hours" if combined else FIELDS[selection],
            day=DAYS[int(day.argmax())],
            site=SERVICES[int(site.argmax())],
            evidence=None if combined else spans[selection],
            read_to_decision_ms=1000 * (time.perf_counter() - start),
        )
        if combined:
            trace["field_evidence"] = {FIELDS[i]: spans[i] for i in requested}
        values = {i: span["value"] if span else None for i, span in spans.items()}
        if self.normalize_clock_spans:
            from .range_reader import clock_value

            values = {i: clock_value(v) if i < 2 else v for i, v in values.items()}
        clauses = [reply(i, values[i]) for i in requested]
        if UNKNOWN in clauses:
            clauses = [UNKNOWN]
        if len(clauses) > 1:
            trace["spoken_clauses"] = clauses
        utterance = " ".join(clauses)
        return utterance, trace

    def plan(self, pack, slots, tick):
        utterance, trace = self.ground(pack, slots, tick)
        if "spoken_clauses" in trace:
            trace["schedule_rendering"] = (
                "whole" if self.whole_schedule_voice else "clauses"
            )
        if "spoken_clauses" in trace and not self.whole_schedule_voice:
            codes = torch.cat(
                [self.speaker.prepare(s) for s in trace["spoken_clauses"]], dim=-1
            )
        else:
            codes = self.speaker.prepare(utterance)
        return codes, utterance, trace


class Session(DuplexSession):
    max_turn_ticks = 192

    def __init__(
        self, engine, pack, *, endpoint_grace_ticks=0, completion_grace_ticks=2
    ):
        if getattr(engine, "completion", None) is not None:
            if endpoint_grace_ticks:
                raise ValueError(
                    "Choose either a learned endpoint or fixed endpoint grace"
                )
            endpoint_grace_ticks = completion_grace_ticks
        super().__init__(engine, endpoint_grace_ticks=endpoint_grace_ticks)
        self.catalog = Ledger(pack, SimpleNamespace(records=1), Role(1, "", ""))
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.revision = 0

    def grace_for_pause(self, events):
        gate = getattr(self.engine, "completion", None)
        if gate is None:
            return super().grace_for_pause(events)
        seq = torch.stack(self.turn[-self.max_turn_ticks :])[None]
        commit = gate.complete(self.engine.listener, seq)
        events.append({"kind": "turn_completion", "commit": commit})
        return 0 if commit else self.endpoint_grace_ticks

    def invalidate(self):
        self.revision += 1
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None

    def replace_pack(self, pack):
        self.catalog.replace_pack(pack)
        self.invalidate()
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        # A finished generator can still have frames queued in the browser.
        self.epoch += 1
        self.last_signal = -100

    def decide(self, seq):
        self.invalidate()
        slots = self.engine.slots(seq)
        self.pending = self.worker.submit(
            self.engine.plan, self.catalog.pack, slots, self.tick
        )
        return [
            {
                "kind": "lookup",
                "revision": self.revision,
                "endpoint_grace_ticks": self.pause_grace_ticks,
            }
        ]

    def before_output(self, events):
        if any(e["kind"] == "onset" for e in events):
            self.invalidate()
        if self.pending is None or not self.pending.done():
            return
        codes, text, trace = self.pending.result()
        self.pending = None
        self.epoch += 1
        self.stream = self.engine.speaker.decode(codes)
        events.append(
            {
                "kind": "grounded",
                "label": text,
                "epoch": self.epoch,
                "revision": self.revision,
                **trace,
            }
        )

    def close(self):
        self.invalidate()
        self.worker.shutdown(wait=True, cancel_futures=True)
        super().close()
