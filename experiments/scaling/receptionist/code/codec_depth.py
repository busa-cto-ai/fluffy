"""Within-frame recurrent selection of Mimi's seven residual acoustic codes."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class CodeTables(NamedTuple):
    semantic: torch.Tensor
    acoustic: torch.Tensor
    norms: torch.Tensor
    scale: torch.Tensor
    temperature: torch.Tensor

    @classmethod
    def from_quantizer(cls, q):
        layers = q.rvq_rest.vq.layers[: q.rvq_rest.n_q]
        if len(layers) != 7 or any(
            not isinstance(layer.project_in, nn.Identity)
            or not isinstance(layer.project_out, nn.Identity)
            for layer in layers
        ):
            raise ValueError(
                "Expected seven residual books in the shared Mimi centroid space"
            )
        semantic = q.rvq_first.vq.layers[0].embedding.detach()
        acoustic = torch.stack([layer.embedding.detach() for layer in layers])
        norms = acoustic.square().sum(-1)
        return cls(
            semantic,
            acoustic,
            norms,
            norms.mean(-1).div(acoustic.size(-1)).sqrt(),
            0.15 * norms.median(-1).values,
        )


class DepthHead(nn.Module):
    def __init__(self, mode, *, frame_dim=512, centroid_dim=256, width=160, stages=7):
        super().__init__()
        if mode not in ("conditioned", "blind"):
            raise ValueError("Unknown depth input")
        self.mode = mode
        self.frame = nn.Sequential(
            nn.LayerNorm(frame_dim), nn.Linear(frame_dim, width), nn.Tanh()
        )
        self.stage = nn.Embedding(stages, width)
        self.previous = nn.Linear(centroid_dim, width, bias=False)
        self.advance = nn.GRUCell(width, width)
        self.correction = nn.Linear(width, centroid_dim)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, frame, projected, first, tables, *, reference=None, valid=None):
        """Hard IDs drive both rollout and decoding. Optional losses use aligned targets."""
        shape = first.shape
        residual = projected.flatten(0, -2)
        hidden = self.frame(frame.flatten(0, -2))
        previous = F.embedding(first.flatten(), tables.semantic)
        ids = []
        losses = []
        # Straight-through embedding expectation is needed only for waveform/embedding training.
        vectors = []
        for k, book in enumerate(tables.acoustic.unbind()):
            feedback = F.layer_norm(previous, (previous.size(-1),))
            if k and self.mode == "blind":
                feedback = torch.zeros_like(feedback)
            hidden = self.advance(
                self.stage.weight[k] + self.previous(feedback), hidden
            )
            corrected = residual + self.correction(hidden) * tables.scale[k]
            scores = 2 * corrected @ book.T - tables.norms[k]
            choice = scores.argmax(-1)
            previous = book[choice]
            ids.append(choice.reshape(shape))
            if reference is not None:
                with torch.no_grad():
                    # The best target after our own choices can differ from the recorded ID.
                    target_residual = reference.flatten(0, -2) - (
                        projected.flatten(0, -2) - residual
                    )
                    target = (2 * target_residual @ book.T - tables.norms[k]).argmax(-1)
                logits = scores / tables.temperature[k]
                losses.append(
                    F.cross_entropy(logits[valid.flatten()], target[valid.flatten()])
                )
                top, index = logits.topk(8)
                soft = (top.softmax(-1).unsqueeze(-1) * book[index]).sum(1)
                vectors.append(previous + (soft - soft.detach()))
            residual = residual - previous
        codes = torch.stack(ids, dim=1)
        if reference is None:
            return codes
        return (
            codes,
            torch.stack(losses).mean(),
            torch.stack(vectors).sum(0).reshape_as(projected),
        )
