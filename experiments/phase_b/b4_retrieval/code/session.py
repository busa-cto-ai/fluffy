"""Autonomous SEARCH/READ on the B3 speaker's live audio clock."""

from pathlib import Path

import torch

from experiments.phase_b.b3_evidence.code.session import Engine as SpeechEngine
from experiments.phase_b.b3_evidence.code.session import Session as SpeechSession
from src.admission import file_hash
from src.model_store import verify_release

from .policy import AUDIO, WEIGHTS, Policy
from .runtime import PROFILES, Retrieval, catalog


class Engine(SpeechEngine):
    def __init__(self, device="cuda", weights=None, *, model_dir=None):
        if model_dir is None:
            super().__init__(
                Path("runs/b3-averaged/reader.pt"),
                AUDIO,
                device,
                Path("runs/b3-phrase-voice/model.pt"),
                Path("runs/b3-router-temporal/route.pt"),
            )
            weights = weights or WEIGHTS
        else:
            if weights is not None:
                raise ValueError("A release already specifies the retrieval checkpoint")
            model_dir = Path(model_dir)
            verify_release("b4-handbook-v1", model_dir)
            super().__init__(
                model_dir / "reader.pt",
                model_dir,
                device,
                model_dir / "fact-voice.pt",
                model_dir / "route.pt",
                listener_path=model_dir / "direct-listener.pt",
                speech_path=model_dir / "direct-voice.pt",
                mimi_path=model_dir / "mimi.safetensors",
                bert_dir=model_dir / "bert",
            )
            weights = model_dir / "retrieval.pt"
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        if saved["listener"] != self.checkpoints["questions"]:
            raise ValueError("Acoustic encoder mismatch")
        self.policy = Policy(len(self.reader.encoder.tokenizer)).eval()
        self.policy.load_state_dict(saved["weights"])
        self.checkpoints["retrieval"] = file_hash(weights)


class Session(SpeechSession):
    profiles = PROFILES
    catalog = staticmethod(catalog)

    def __init__(self, engine, profile="standard"):
        super().__init__(engine)
        self.tools = Retrieval(engine, profile, catalog_fn=self.catalog)

    def close(self):
        self.tools.close()
        super().close()

    def select_handbook(self, profile):
        if profile not in self.profiles:
            return {"kind": "invalid_handbook", "tick": self.tick}
        event = {"kind": "handbook", "profile": profile, "tick": self.tick}
        if profile == self.tools.profile:
            return event
        replacement = Retrieval(self.engine, profile, catalog_fn=self.catalog)
        # An already-running worker can finish against its immutable old pack.
        # Only the new ledger is polled, so the old result can never be published.
        self.tools.new_turn(interrupted=True)
        self.tools.close(wait=False)
        self.tools = replacement
        self.query = self.answer = self.memory = self.notes.bank = None
        self.notes.visible = 0
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self.last_signal = -100
        self.epoch += 1
        return dict(event, invalidate_epoch=self.epoch)

    def decide(self, seq):
        events = super().decide(seq)
        if self.query is not None and self.memory is not None:
            state = (
                self.engine.questions.readout(self.query.to(self.engine.device))
                .softmax(-1)
                .cpu()
            )
            events.append(self.tools.start(state, self.tick))
        return events

    def before_output(self, events):
        if any(e["kind"] == "onset" for e in events):
            events.extend(
                self.tools.new_turn(any(e["kind"] == "interrupt" for e in events))
            )
            self.notes.bank = None
        events.extend(self.tools.poll(self.tick))
        if self.tools.future is not None:
            return
        if self.tools.bank is not None and not self.tools.ledger.pack.allows(
            self.tools.record.row, self.tick
        ):
            self.tools.bank = None
        self.notes.bank = self.tools.bank
        self.notes.visible = self.tools.ledger.revision
        super().before_output(events)
