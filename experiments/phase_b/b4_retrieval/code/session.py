"""Autonomous SEARCH/READ on the B3 speaker's live audio clock."""

from pathlib import Path

import torch

from experiments.phase_b.b3_evidence.code.session import Engine as SpeechEngine
from experiments.phase_b.b3_evidence.code.session import Session as SpeechSession
from src.admission import file_hash

from .policy import AUDIO, WEIGHTS, Policy
from .runtime import Retrieval


class Engine(SpeechEngine):
    def __init__(self, device="cuda", weights=WEIGHTS):
        super().__init__(
            Path("runs/b3-averaged/reader.pt"),
            AUDIO,
            device,
            Path("runs/b3-phrase-voice/model.pt"),
            Path("runs/b3-router-temporal/route.pt"),
        )
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        if saved["listener"] != self.checkpoints["questions"]:
            raise ValueError("Acoustic encoder mismatch")
        self.policy = Policy(len(self.reader.encoder.tokenizer)).eval()
        self.policy.load_state_dict(saved["weights"])
        self.checkpoints["retrieval"] = file_hash(weights)


class Session(SpeechSession):
    def __init__(self, engine, profile="standard"):
        super().__init__(engine)
        self.tools = Retrieval(engine, profile)
        self.started = False

    def close(self):
        self.tools.close()
        super().close()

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
            self.started = True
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
