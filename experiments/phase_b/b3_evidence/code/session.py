"""B2 duplex session conditioned by asynchronously supplied, versioned text banks."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.phase_b.b2_duplex.code.listener import Listener
from experiments.phase_b.b2_duplex.code.session import Engine as DuplexEngine
from experiments.phase_b.b2_duplex.code.session import Session as DuplexSession
from src.admission import file_hash
from src.synthesis import load, pcm_chunks

from .data import ANSWERS, INTENTS, TOPICS
from .reader import GroundedReader, passage
from .route import router
from .span_reader import SpanReader


class Engine(DuplexEngine):
    def __init__(
        self,
        reader_path,
        audio_path,
        device="cuda",
        voice=None,
        route=None,
        *,
        listener_path=Path("runs/b2-duplex-01/listener.pt"),
        speech_path=Path("runs/content-speech-connected-01/model.pt"),
        mimi_path=None,
        bert_dir=None,
    ):
        super().__init__(listener_path, speech_path, device, mimi_path=mimi_path)
        q = torch.load(
            audio_path / "questions.pt", weights_only=True, map_location="cpu"
        )
        r = torch.load(reader_path, weights_only=True, map_location="cpu")
        if (
            tuple(q["intents"]) != INTENTS
            or tuple(r["answers"]) != ANSWERS
            or file_hash(audio_path / "questions.pt") != r["listener"]
        ):
            raise ValueError("Grounding inventory or acoustic checkpoint mismatch")
        self.questions = Listener(q["inputs"], classes=len(INTENTS)).eval().to(device)
        self.questions.load_state_dict(q["weights"])
        self.voice = load(voice or audio_path / "voice/model.pt", device)
        if r.get("architecture") == "span":
            self.reader = SpanReader(
                r["encoder"],
                sentence=r.get("sentence", False),
                semantic=r.get("semantic", False),
                local=r.get("roles", False),
                bert_dir=bert_dir,
            )
        else:
            self.reader = GroundedReader(r["encoder"], bert_dir=bert_dir)
        self.reader.eval()
        missing, extra = self.reader.load_state_dict(r["weights"], strict=False)
        if extra or any(not k.startswith("encoder.bert.") for k in missing):
            raise ValueError("Incomplete grounding head")
        self.reader_hash = file_hash(reader_path)
        self.encoder = r["encoder"]
        self.checkpoints = {
            "reader": self.reader_hash,
            "questions": r["listener"],
            "fact_voice": file_hash(voice or audio_path / "voice/model.pt"),
        }

        self.route = None
        self.temporal_route = False
        if route is not None:
            weights = torch.load(route, map_location="cpu", weights_only=True)
            if (
                weights["direct"] != self.listener_hash
                or weights["questions"] != r["listener"]
            ):
                raise ValueError("Turn router requires its original acoustic encoders")
            self.temporal_route = weights.get("temporal", False)
            self.route = (
                (Listener(q["inputs"], classes=1) if self.temporal_route else router())
                .eval()
                .to(device)
            )
            self.route.load_state_dict(weights["weights"])
            self.checkpoints["route"] = file_hash(route)

    def say_fact(self, answer):
        if answer in ("red", "blue"):
            return self.reply(answer)
        return pcm_chunks(
            self.voice,
            self.output,
            self.voice.content.weight.detach()[[self.voice.ids[answer]]],
        )


class SuppliedBank:
    """A CPU worker encodes both complete excerpts before the audio thread sees either."""

    def __init__(self, reader):
        self.reader = reader
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="b3-read")
        self.future = None
        self.version = 0
        self.visible = 0
        self.bank = None
        self.submitted = 0.0

    def supply(self, texts):
        if not isinstance(texts, (tuple, list)) or len(texts) > 2:
            raise ValueError("Supply zero, one or two English excerpts")
        for i, text in enumerate(texts):
            passage(text, i)
        if self.future:
            self.future.cancel()
        self.version += 1
        self.submitted = time.perf_counter()
        self.bank = None

        def encode(version, values):
            with torch.inference_mode():
                return version, self.reader.bank(values), time.perf_counter()

        self.future = self.worker.submit(encode, self.version, tuple(texts))
        return self.version

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        version, bank, encoded = self.future.result()
        self.future = None
        if version != self.version:
            raise RuntimeError("Stale publication")
        self.bank = bank
        self.visible = version
        now = time.perf_counter()
        return {
            "kind": "visible",
            "revision": version,
            "rows": 0 if bank is None else len(bank.k),
            "encoded_to_visible_ms": round((now - encoded) * 1000, 3),
            "encode_ms": round((encoded - self.submitted) * 1000, 3),
            "result_to_visible_ms": round((now - self.submitted) * 1000, 3),
        }

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)


class Session(DuplexSession):
    question_intents = (*TOPICS, "repeat")
    confidence_by_intent = {}

    def __init__(self, engine):
        super().__init__(engine)
        self.notes = SuppliedBank(engine.reader)
        self.memory = None
        self.query = None
        self.answer = None
        self.wait_from = 0

    def supply(self, texts):
        return self.notes.supply(texts)

    def close(self):
        self.notes.close()
        super().close()

    def decide(self, seq):
        engine = self.engine
        length = torch.tensor([seq.shape[1]], device=engine.device)
        hidden = engine.questions.representation(seq, length)
        probs = engine.questions.readout(hidden).softmax(-1)[0]
        intent = INTENTS[int(probs.argmax())]
        direct_turn = False
        if engine.temporal_route:
            direct_turn = bool(engine.route(seq, length).item() < 0)
        elif engine.route is not None:
            joint = torch.cat([hidden, engine.listener.representation(seq, length)], -1)
            direct_turn = bool(engine.route(joint).item() < 0)
        if (
            self.overflow
            or direct_turn
            or intent not in self.question_intents
            or float(probs.max()) < self.confidence_by_intent.get(intent, 0.60)
        ):
            self.query = None
            self.answer = None
            return self.unmatched_turn(seq, intent, float(probs.max()), direct_turn)
        # Only the continuous acoustic state carries the referent into cross-attention.
        if intent in TOPICS:
            self.memory = hidden.cpu()
        self.query = self.memory if self.memory is not None else torch.zeros(1, 192)
        self.wait_from = self.tick
        self.answer = None
        return [
            {
                "kind": "question",
                "intent": intent,
                "confidence": round(float(probs.max()), 4),
            }
        ]

    def unmatched_turn(self, seq, intent, confidence, direct_turn):
        return super().decide(seq)

    def answer_label(self, logits):
        return ANSWERS[int(logits.argmax())] if self.memory is not None else "unknown"

    def before_output(self, events):
        pub = self.notes.poll()
        if pub:
            events.append(pub)
        if any(e["kind"] == "onset" for e in events):
            self.query = None
            self.answer = None
        if self.query is None:
            return
        if self.answer is not None and self.stream is None:
            self.query = None
            return
        if self.notes.future and self.tick - self.wait_from < 12:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
                self.epoch += 1
                self.answer = None
            return
        logits = self.engine.reader(self.query, self.notes.bank)[0]
        answer = self.answer_label(logits)
        if answer == self.answer:
            return
        if self.stream is not None:
            self.stream.close()
        self.epoch += 1
        self.answer = answer
        self.stream = self.engine.say_fact(answer)
        events.append(
            {
                "kind": "grounded",
                "label": answer,
                "revision": self.notes.visible if self.notes.future is None else None,
                "epoch": self.epoch,
                "confidence": round(float(logits.softmax(-1).max()), 4),
            }
        )
