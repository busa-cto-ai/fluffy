"""Verify proposed opening and closing times against a whole English READ passage."""

from dataclasses import dataclass
from dataclasses import field as record_field

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.admission import file_hash

from .corpus import DAYS, WORK
from .range_reader import features

ASSETS = WORK / "nli-deberta-v3-small"
REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
MODEL_SHA = "ebc79588dd73ccfb6a3f6078519cfbf512c5305384c5ea1845bc71cd32216e86"
WIDTH = 768
DIM = WIDTH * 2 + 9


def hypothesis(day, field, literal):
    verb = "begin" if field == 0 else "end"
    return f"On {DAYS[day]}, visiting hours for members of the public at this location {verb} at {literal}."


class Entailment(nn.Module):
    def __init__(self):
        super().__init__()
        if file_hash(ASSETS / "model.safetensors") != MODEL_SHA:
            raise ValueError("Unexpected entailment model weights")
        self.tokenizer = AutoTokenizer.from_pretrained(ASSETS, local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                ASSETS, local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        if self.model.config.id2label != {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }:
            raise ValueError("Unexpected inference labels")

    @torch.inference_mode()
    def encode(self, body, proposals, device):
        claims = [hypothesis(q.day, q.field, q.span["value"]) for q in proposals]
        encoded = self.tokenizer(
            [body] * len(claims),
            claims,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=False,
        )
        if encoded.input_ids.size(1) > self.model.config.max_position_embeddings:
            return None
        offsets = encoded.pop("offset_mapping")
        masks = []
        for i, q in enumerate(proposals):
            lo, hi = q.span["span"]
            premise = torch.tensor([side == 0 for side in encoded.sequence_ids(i)])
            mask = premise & (offsets[i, :, 0] < hi) & (lo < offsets[i, :, 1])
            if not mask.any():
                raise ValueError("Clock occurrence missing from full premise")
            masks.append(mask)
        out = self.model(**encoded.to(device), output_hidden_states=True)
        x = out.hidden_states[-1].float()
        mask = torch.stack(masks).to(device)
        occurrence = (mask[:, None, :].float() @ x).squeeze(1) / mask.sum(
            1, keepdim=True
        )
        return torch.cat((x[:, 0], occurrence), dim=1), out.logits.float()


@dataclass
class Proposal:
    day: int
    field: int
    rank: int
    span: dict
    pointer: float
    context: torch.Tensor


@dataclass
class ServiceBank:
    base: object
    body: str | None = None
    spans: list | None = None
    vectors: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    accepted: dict = record_field(default_factory=dict)


def propose(parent, bank, day, field, body, off):
    if bank.body is None:
        bank.vectors, bank.spans = features(body, off, bank.base.x)
        bank.logits = parent.ranges(bank.vectors)
        bank.body = body
    if body != bank.body:
        raise ValueError("Different passage for cached clock proposals")
    scores = bank.logits[:, day * 2 + field]
    if len(scores) == 0:
        return []
    order = torch.argsort(scores, descending=True, stable=True)[:2].tolist()
    if float(scores[order[0]]) <= 0:
        return []
    return [
        Proposal(
            day,
            field,
            rank,
            bank.spans[j],
            float(scores[j]),
            bank.vectors[j, : WIDTH * 2],
        )
        for rank, j in enumerate(order)
    ]


def inputs(vectors, proposals):
    cues = vectors.new_zeros((len(proposals), 9))
    for i, q in enumerate(proposals):
        cues[i, q.day] = 1
        cues[i, 5 + q.field] = 1
        cues[i, 7] = max(-16, min(16, q.pointer)) / 8
        cues[i, 8] = q.rank
    return torch.cat((vectors, cues), dim=1)


class SupportHead(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(DIM, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1)
        )


class ServiceReader(nn.Module):
    def __init__(self, parent, mode, threshold):
        super().__init__()
        if mode not in ("context", "nli", "zero"):
            raise ValueError(mode)
        self.parent = parent.requires_grad_(False)
        self.mode = mode
        self.threshold = threshold
        self.verifier = Entailment() if mode != "context" else None
        self.support = SupportHead() if mode != "zero" else None

    def publish(self, x, g):
        return ServiceBank(self.parent.publish(x, g))

    @torch.inference_mode()
    def extract(self, bank, day, field, body, offsets):
        d, f = int(day.argmax(-1).item()), int(field.argmax(-1).item())
        if f == 2 or not bank.base.use_ranges:
            return self.parent.extract(bank.base, day, field, body, offsets)
        if bank.body is not None and body != bank.body:
            raise ValueError("Different passage for cached support decisions")
        if (d, f) not in bank.accepted:
            props = propose(self.parent, bank, d, f, body, offsets)
            choice = None
            if props:
                enc = (
                    self.verifier.encode(body, props, bank.base.x.device)
                    if self.verifier is not None
                    else None
                )
                if self.mode == "zero" and enc is not None:
                    choice = next(
                        (
                            q.span
                            for q, logits in zip(props, enc[1], strict=True)
                            if int(logits.argmax()) == 1
                        ),
                        None,
                    )
                elif self.mode == "context" or enc is not None:
                    v = (
                        torch.stack([q.context for q in props])
                        if self.mode == "context"
                        else enc[0]
                    )
                    scores = self.support(inputs(v, props)).flatten()
                    best = int(scores.argmax())
                    if float(scores[best]) >= self.threshold:
                        choice = props[best].span
            bank.accepted[d, f] = choice
        return bank.accepted[d, f]
