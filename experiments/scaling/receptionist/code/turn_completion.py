"""Estimate readiness to answer at a quiet boundary using the frozen caller encoder."""

import torch
from torch import nn

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS
from src.admission import file_hash


@torch.inference_mode()
def boundary_features(listener, seq):
    # Exclude all four quiet frames. This prevents differences in the digital
    # tails of synthetic recordings from identifying the end of a question.
    spoken = seq[:, :-QUIET_TICKS]
    h = listener.states(spoken)
    pooled = listener.pool(h).softmax(1).transpose(1, 2) @ h
    return torch.cat((pooled.flatten(1), h[:, -1]), dim=1)


class CompletionGate(nn.Module):
    def __init__(self, kind, width=192):
        super().__init__()
        if kind not in ("acoustic", "duration"):
            raise ValueError("Unknown turn-completion input")
        self.kind = kind
        self.head = nn.Linear(4 * width if kind == "acoustic" else 1, 1)

    def forward(self, x):
        return self.head(x).squeeze(-1)

    @torch.inference_mode()
    def complete(self, listener, seq):
        if self.kind == "acoustic":
            x = boundary_features(listener, seq)
        else:
            x = seq.new_tensor([[seq.size(1) - QUIET_TICKS]]).log1p()
        return bool(self(x).item() >= 0)

    @classmethod
    def load(cls, path, listener_path, device):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle["listener"] != file_hash(listener_path):
            raise ValueError("Turn-completion checkpoint requires a different listener")
        model = cls(bundle["kind"])
        model.load_state_dict(bundle["model"])
        return model.eval().to(device)
