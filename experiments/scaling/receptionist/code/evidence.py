"""Fully published token banks with question-conditioned evidence and extractive speech content."""

import argparse
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from src.admission import file_hash

from .corpus import DAYS, FIELDS, SERVICES, SIZES, SPLITS, WORK, schedule, write_json


class TextWorker:
    def __init__(self, name, device, *, directory=None):
        self.name = name
        self.device = device
        if name == "tiny":
            from src.evidence import PassageEncoder

            enc = PassageEncoder(64, directory=directory)
            self.encoder, self.tok = enc.bert, enc.tokenizer
        else:
            directory = directory or WORK / "modernbert-base"
            self.tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            self.encoder = AutoModel.from_pretrained(
                directory,
                local_files_only=True,
                attn_implementation="eager",
            )
        self.encoder.eval().requires_grad_(False).to(device)
        self.width = self.encoder.config.hidden_size

    @torch.inference_mode()
    def encode(self, body, title="Visitor handbook", section="entry"):
        if len(body.encode()) > 4096:
            raise ValueError("READ exceeds the 4096-byte working bank")
        prefix = f"Source title: {title}. Section: {section}. Passage: "
        tokens = self.tok(
            prefix + body, return_offsets_mapping=True, return_tensors="pt"
        )
        offsets = tokens.pop("offset_mapping")[0].tolist()
        if tokens.input_ids.shape[1] > 512:
            raise ValueError(
                "Matched encoders accept up to 512 positions including metadata"
            )
        if self.name != "tiny":
            tokens.pop("token_type_ids", None)
        states = self.encoder(**tokens.to(self.device)).last_hidden_state[0].float()
        bounds = [(max(0, a - len(prefix)), b - len(prefix)) for a, b in offsets]
        idx = [i for i, (a, b) in enumerate(bounds) if b > a and body[a:b].strip()]
        # Each BPE tokenizer may include the preceding space in its offset.
        offsets = []
        for i in idx:
            a, b = bounds[i]
            while a < b and body[a].isspace():
                a += 1
            offsets.append((a, b))
        ends = [m.end() for m in re.finditer(r"[.!?](?:\s+|$)", body)]
        groups = torch.tensor([sum(end <= a for end in ends) for a, _ in offsets])
        return states[idx].cpu().half(), groups, offsets


def label_bank(body, keys, x, g, offsets):
    labels = []
    for key in keys.values():
        if key is None:
            labels.append((-1, -1, -1))
        else:
            a, b = key["span"]
            left = next(i for i, (start, end) in enumerate(offsets) if start <= a < end)
            right = next(
                i for i, (start, end) in enumerate(offsets) if start < b <= end
            )
            assert body[offsets[left][0] : offsets[right][1]] == key["value"]
            labels.append((int(g[left]), left, right))
    return {
        "x": x,
        "g": g,
        "labels": torch.tensor(labels),
        "body": body,
        "offsets": offsets,
    }


def build(worker, split, *, extra=False):
    if extra and split != "train":
        raise ValueError("Extra schedules are training-only")
    records = []
    episodes = (
        range(SIZES[split], SIZES[split] + 1536) if extra else range(SIZES[split])
    )
    for ep in episodes:
        for rev in (1, 2):
            site = ep % len(SERVICES)
            body, keys = schedule(split, ep, rev, site, irrelevant=ep % 11 == 0)
            title = (
                f"{SERVICES[site].capitalize()} visitor schedule"
                if extra
                else "Visitor handbook"
            )
            x, g, offsets = worker.encode(body, title=title)
            records.append(label_bank(body, keys, x, g, offsets))
    dest = WORK / "banks" / worker.name
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / ("train-extra.pt" if extra else split + ".pt")
    temp = target.with_suffix(".tmp")
    torch.save(records, temp)
    temp.replace(target)


def sentence_features(x, memberships):
    """First token and mean of all contextual tokens in each sentence."""
    first = (
        memberships.to(torch.int64).argmax(-1)[:, :, None].expand(-1, -1, x.size(-1))
    )
    mean = memberships.to(x.dtype) @ x / memberships.sum(-1, keepdim=True).clamp_min(1)
    return torch.cat([x.gather(1, first), mean], dim=-1)


class SpanPolicy(nn.Module):
    """Learn which sentence supports a request and which token span supplies its value."""

    def __init__(self, inputs, width=128, *, applicability=False):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, width), nn.GELU()
        )
        self.local = nn.Conv1d(width, width, 5, padding=2)
        self.sentence_key = nn.Linear(width, width)
        self.sentence_query = nn.Linear(len(DAYS) + len(FIELDS), width)
        self.left = nn.Linear(width, width)
        self.right = nn.Linear(width, width)
        self.field_query = nn.Linear(len(FIELDS), width)
        self.null = nn.Parameter(torch.zeros(1, width))
        self.scale = width**-0.5
        self.superseded = nn.Linear(inputs * 2, 1) if applicability else None

    @classmethod
    def from_bundle(cls, bundle):
        if "fusion_parent" in bundle:
            from .service_fusion import FusionReader

            parent = bundle["fusion_parent"]
            if (parent["encoder"], parent["inputs"]) != ("modern", 768) or (
                bundle["encoder"], bundle["inputs"]
            ) != (parent["encoder"], parent["inputs"]):
                raise ValueError("Service fusion requires the matching passage encoder")
            reader = FusionReader(cls.from_bundle(parent), bundle["speech_mode"])
            reader.head.load_state_dict(bundle["weights"])
            return reader
        if "hours_parent" in bundle:
            from .joint_hours import HoursReader

            parent = bundle["hours_parent"]
            if "range_parent" not in parent or (
                bundle["encoder"],
                bundle["inputs"],
            ) != (parent["encoder"], parent["inputs"]):
                raise ValueError("Joint hours require the matching range reader")
            model = HoursReader(
                cls.from_bundle(parent),
                parent["inputs"],
                bundle["paired_hours"],
                bundle["shortlist"],
            )
            model.hours.load_state_dict(bundle["weights"])
            return model
        if "service_parent" in bundle:
            from .service_reader import WIDTH, ServiceReader

            parent = bundle["service_parent"]
            if (
                "range_parent" not in parent
                or parent["inputs"] != bundle["inputs"]
                or parent["encoder"] != bundle["encoder"]
                or (bundle["inputs"], bundle["encoder"]) != (WIDTH, "modern")
            ):
                raise ValueError("Service verifier requires the matching clock pointer")
            model = ServiceReader(
                cls.from_bundle(parent),
                bundle["service_mode"],
                bundle["support_threshold"],
            )
            if model.support is not None:
                model.support.load_state_dict(bundle["weights"])
            elif bundle["weights"]:
                raise ValueError("Unexpected trained weights for the frozen verifier")
            return model
        if "range_parent" in bundle:
            from .range_reader import ClockRangeReader

            parent = bundle["range_parent"]
            if (parent["inputs"], parent["encoder"]) != (
                bundle["inputs"],
                bundle["encoder"],
            ):
                raise ValueError("Clock pointer and parent require the same encoder")
            model = ClockRangeReader(cls.from_bundle(parent), bundle["inputs"])
            model.ranges.load_state_dict(bundle["weights"])
            return model
        if bundle.get("decision_factors") and not bundle.get("token_authority"):
            raise ValueError("Decision factors require the token authority reader")
        if bundle.get("token_authority") and not bundle.get("sentence_field_binding"):
            raise ValueError("Token authority pooling requires a sentence field reader")
        if bundle.get("sentence_field_binding"):
            from .binding_reader import BindingReader

            if not (
                bundle.get("ordinary_fields") and bundle.get("contextual_scope")
            ) or bundle.get("field_authority"):
                raise ValueError(
                    "Sentence field binding requires an ordinary scoped reader"
                )
            model = BindingReader(
                bundle["inputs"],
                bundle["operator_head"],
                token_authority=bundle.get("token_authority", False),
            )
            if bundle.get("decision_factors"):
                from .decision_reader import DecisionBindingHead

                model.binding = DecisionBindingHead(bundle["inputs"])
        elif bundle.get("field_authority"):
            from .scope_support import SupportedReader

            if not (bundle.get("ordinary_fields") and bundle.get("contextual_scope")):
                raise ValueError("Field authority requires the scoped reader")
            model = SupportedReader(bundle["inputs"], bundle["operator_head"])
        elif bundle.get("contextual_scope"):
            from .scope_reader import ScopedReader

            if not bundle.get("ordinary_fields"):
                raise ValueError("Contextual scope requires the ordinary field reader")
            model = ScopedReader(bundle["inputs"], bundle["operator_head"])
        elif bundle.get("ordinary_fields"):
            from .ordinary_fields import OrdinaryFieldReader

            model = OrdinaryFieldReader(bundle["inputs"], bundle["operator_head"])
        elif "operator_head" in bundle:
            from .operator_reader import OperatorReader

            model = OperatorReader(bundle["inputs"], bundle["operator_head"])
        elif bundle.get("inheritance_reader"):
            from .inheritance_reader import InheritanceReader

            model = InheritanceReader(bundle["inputs"])
        elif bundle.get("governing_rule_reader"):
            from .governing_reader import GoverningReader

            model = GoverningReader(bundle["inputs"])
        elif "proposal_verifier" in bundle:
            from .proposal_verifier import ProposalVerifier

            if not bundle.get("fact_ranker") or any(
                key in bundle
                for key in (
                    "edition_margin_scale",
                    "edition_threshold",
                    "support_ranker",
                )
            ):
                raise ValueError("Proposal verification requires a frozen fact ranker")
            model = ProposalVerifier(
                bundle["inputs"],
                bundle["proposal_verifier"],
                bundle["acceptance_threshold"],
            )
        elif "edition_margin_scale" in bundle:
            from .edition_margin import EditionMarginRanker

            if not bundle.get("fact_ranker") or any(
                key in bundle for key in ("edition_threshold", "support_ranker")
            ):
                raise ValueError("Edition margins require the original fact ranker")
            model = EditionMarginRanker(
                bundle["inputs"], bundle["edition_margin_scale"]
            )
        elif "edition_threshold" in bundle:
            from .edition_filter import EditionFilteredRanker

            if not bundle.get("fact_ranker") or bundle.get("support_ranker"):
                raise ValueError(
                    "Edition calibration requires the original fact ranker"
                )
            model = EditionFilteredRanker(bundle["inputs"], bundle["edition_threshold"])
        elif bundle.get("fact_ranker"):
            from .fact_ranker import FactRanker
            from .support_ranker import SupportRanker

            kind = SupportRanker if bundle.get("support_ranker") else FactRanker
            model = kind(bundle["inputs"])
        elif bundle.get("sentence_reasoner"):
            from .rule_reader import AlignedRuleReader, RuleReader

            kind = AlignedRuleReader if bundle.get("aligned_rule_keys") else RuleReader
            model = kind(bundle["inputs"])
        else:
            model = cls(
                bundle["inputs"], applicability=bundle.get("applicability", False)
            )
        model.load_state_dict(bundle["weights"])
        return model

    def project_bank(self, x, g):
        h = self.project(x)
        h = h + F.gelu(self.local(h.transpose(1, 2)).transpose(1, 2))
        groups = torch.arange(int(g.max()) + 1, device=x.device)
        memberships = g[:, None, :] == groups[None, :, None]
        sentence = (
            memberships.to(h.dtype) @ h / memberships.sum(-1, keepdim=True).clamp_min(1)
        )
        null = self.null.expand(len(h), 1, -1)
        return (
            self.sentence_key(torch.cat([null, sentence], 1)),
            self.left(h),
            self.right(h),
            memberships,
        )

    def publish(self, x, g):
        keys, left, right, memberships = self.project_bank(x, g)
        valid = memberships.any(-1)
        if self.superseded is not None:
            valid = valid & (
                self.superseded(sentence_features(x, memberships)).squeeze(-1) < 0
            )
        return keys, left, right, valid, g

    def forward(self, bank, day, field):
        sk, lk, rk, valid, _ = bank
        q = self.sentence_query(torch.cat([day, field], -1))
        qs = self.field_query(field)
        sentence = torch.einsum("bqd,bsd->bqs", q, sk) * self.scale
        sentence = sentence.masked_fill(
            ~F.pad(valid, (1, 0), value=True)[:, None], -1e4
        )
        start = torch.einsum("bqd,btd->bqt", qs, lk) * self.scale
        end = torch.einsum("bqd,btd->bqt", qs, rk) * self.scale
        return sentence, start, end

    def extract(self, bank, day, field, body, offsets):
        sent, left, right = self(bank, day, field)
        group = int(sent[0, 0].argmax()) - 1
        if group < 0:
            return None
        same = bank[-1][0] == group
        l = int(left[0, 0].masked_fill(~same, -1e4).argmax())
        pos = torch.arange(len(same), device=same.device)
        r = int(
            right[0, 0].masked_fill(~same | (pos < l) | (pos > l + 9), -1e4).argmax()
        )
        span = (offsets[l][0], offsets[r][1])
        return {"span": list(span), "value": body[slice(*span)]}


def collate(rows, device):
    from torch.nn.utils.rnn import pad_sequence

    x = pad_sequence([r["x"] for r in rows], batch_first=True).to(
        device, dtype=torch.float32
    )
    g = pad_sequence([r["g"] for r in rows], batch_first=True, padding_value=-1).to(
        device
    )
    y = torch.stack([r["labels"] for r in rows]).to(device)
    days = (
        torch.eye(len(DAYS), device=device)
        .repeat_interleave(len(FIELDS), 0)
        .expand(len(x), -1, -1)
    )
    fields = (
        torch.eye(len(FIELDS), device=device)
        .repeat(len(DAYS), 1)
        .expand(len(x), -1, -1)
    )
    return x, g, y, days, fields


@torch.inference_mode()
def validate(model, rows, device):
    correct = total = 0
    for i in range(0, len(rows), 8):
        x, g, y, days, fields = collate(rows[i : i + 8], device)
        bank = model.publish(x, g)
        sent, left, right = model(bank, days, fields)
        predicted = sent.argmax(-1) - 1
        local = g[:, None] == predicted[:, :, None]
        l = left.masked_fill(~local, -1e4).argmax(-1)
        pos = torch.arange(x.size(1), device=device)
        rightmask = local & (pos >= l[:, :, None]) & (pos <= l[:, :, None] + 9)
        r = right.masked_fill(~rightmask, -1e4).argmax(-1)
        correct += int(
            (
                (predicted == y[:, :, 0])
                & ((predicted < 0) | ((l == y[:, :, 1]) & (r == y[:, :, 2])))
            ).sum()
        )
        total += predicted.numel()
    return {"correct": correct, "total": total}


def span_loss(model, x, g, y, days, fields):
    bank = model.publish(x, g)
    sent, l, r = model(bank, days, fields)
    valid = y[:, :, 0] >= 0
    mask = g[:, None, :] == y[:, :, 0, None]
    loss = F.cross_entropy(sent.flatten(0, 1), (y[:, :, 0] + 1).flatten())
    for logits, ref in ((l, y[:, :, 1]), (r, y[:, :, 2])):
        loss = loss + F.cross_entropy(
            logits.masked_fill(~mask, -1e4)[valid], ref[valid], reduction="sum"
        ) / valid.sum().clamp_min(1)
    return loss


def fit(name, out, device):
    torch.manual_seed(171)
    root = WORK / "banks" / name
    train, dev = [torch.load(root / (s + ".pt"), weights_only=True) for s in SPLITS[:2]]
    model = SpanPolicy(train[0]["x"].size(-1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    out.mkdir(parents=True, exist_ok=False)
    progress = []
    best = -1
    for step in range(1, 1251):
        idx = torch.randint(len(train), (12,))
        x, g, y, days, fields = collate([train[i] for i in idx], device)
        loss = span_loss(model, x, g, y, days, fields)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 125 == 0:
            row = {"step": step, **validate(model, dev, device)}
            progress.append(row)
            print(name, row, flush=True)
            if row["correct"] > best:
                best = row["correct"]
                torch.save(
                    {
                        "inputs": x.size(-1),
                        "weights": model.state_dict(),
                        "encoder": name,
                    },
                    out / "reader.pt",
                )
    write_json(
        out / "fit.json",
        {
            "seed": 171,
            "train_sha256": file_hash(root / "train.pt"),
            "development": progress,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["encode", "fit"])
    p.add_argument("encoder", choices=["tiny", "modern"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--extra",
        action="store_true",
        help="Encode 1,536 additional training schedule seeds with serving titles.",
    )
    a = p.parse_args()
    if a.command == "fit":
        fit(a.encoder, a.out, a.device)
    else:
        worker = TextWorker(a.encoder, a.device)
        for split in ("train",) if a.extra else SPLITS[:2]:
            build(worker, split, extra=a.extra)
