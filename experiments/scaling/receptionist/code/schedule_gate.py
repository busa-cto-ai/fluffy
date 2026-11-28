"""Opt-in schedule lookup decision made from the caller's causal speech states."""

import math

import torch

from src.admission import file_hash

from .callers import HoursReadout
from .session import Session


def enable(engine, path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["listener"] != engine.checkpoints["listener"] or not math.isfinite(
        bundle["threshold"]
    ):
        raise ValueError(
            "This action checkpoint requires its fitted listener and threshold"
        )
    head = HoursReadout(engine.listener.pool.in_features)
    head.load_state_dict(bundle["model"])
    engine.schedule_gate = head.eval().to(engine.device)
    engine.schedule_threshold = bundle["threshold"]
    engine.checkpoints["schedule_gate"] = file_hash(path)


class ScheduleSession(Session):
    @torch.inference_mode()
    def decide(self, seq):
        hidden = self.engine.listener.states(seq)
        n = torch.tensor([seq.size(1)], device=seq.device)
        margin = (
            float(self.engine.schedule_gate(hidden, n).item())
            - self.engine.schedule_threshold
        )
        if margin < 0:
            self.invalidate()
            return [
                {"kind": "lookup_skipped", "margin": margin, "revision": self.revision}
            ]
        events = super().decide(seq)
        events[0]["schedule_margin"] = margin
        return events
