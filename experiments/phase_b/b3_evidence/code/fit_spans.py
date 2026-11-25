"""Learn support-token attention and grounded facts from generated training notes."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .data import ANSWERS, INTENTS, NOTES, ROOT, TOPICS
from .span_reader import SpanReader

UNSUPPORTED = {
    "hours": ["Friday times will be published later.", "The office opens at noon."],
    "badge": [
        "The badge desk has not been assigned.",
        "Pick up credentials at the north door.",
    ],
    "access": ["The current code is unavailable.", "Use visitor code R-9999."],
    "light": ["No light has been assigned.", "The lamp is green."],
}


def span(model, kind, text, value, start):
    assert text[start : start + len(value)] == value
    if kind == "gru":
        return list(
            range(len(text[:start].encode()), len(text[: start + len(value)].encode()))
        )
    tokens = model.encoder.tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )["offset_mapping"]
    return [
        i for i, (a, b) in enumerate(tokens) if a < start + len(value) and b > start
    ]


def train(
    audio,
    out,
    kind,
    device,
    steps,
    regularize=False,
    paired=False,
    relations=False,
    sentence=False,
    semantic=False,
    roles=False,
    average=False,
):
    torch.manual_seed(103)
    rng = random.Random(103)
    saved = torch.load(audio / "train-states.pt", weights_only=True)
    assert saved["listener"] == file_hash(audio / "questions.pt")
    x = saved["states"].to(device)
    ids = saved["labels"].to(device)
    choices = [torch.where(ids == INTENTS.index(t))[0] for t in TOPICS]
    extra = json.loads((ROOT / "data/varied.json").read_text())
    if roles and not (sentence and relations and paired):
        raise ValueError(
            "Role training requires paired sentence context and relation examples"
        )
    if sentence and (regularize or kind != "bert"):
        raise ValueError("Sentence context requires the full BERT states")
    reader = SpanReader(kind, sentence=sentence, semantic=semantic, local=roles).to(
        device
    )
    if semantic:
        saved_listener = torch.load(
            audio / "questions.pt", map_location="cpu", weights_only=True
        )["weights"]
        reader.intent_projection.load_state_dict(
            {
                k.removeprefix("readout."): v
                for k, v in saved_listener.items()
                if k.startswith("readout.")
            }
        )
        reader.intent_projection.requires_grad_(False)
    opt = torch.optim.AdamW(
        (p for p in reader.parameters() if p.requires_grad), lr=0.0015
    )
    cache = {} if kind == "bert" else None
    out.mkdir(parents=True, exist_ok=False)
    clauses = (
        json.loads((ROOT / "data/relations.json").read_text()) if relations else {}
    )
    moving = {}
    for step in range(steps):
        topics = rng.sample(TOPICS, rng.choice([1, 2, 2, 2]))
        plans = []
        for topic in topics:
            spec = NOTES[topic]
            value = rng.choice(spec["values"])
            other = next(v for v in spec["values"] if v != value)
            template = (
                rng.choice(UNSUPPORTED[topic])
                if rng.random() < 0.15
                else rng.choice(
                    spec["train"]
                    + extra[topic]
                    + ["{}.", "Current selection: {}.", "Use {}."]
                )
            )
            if relations and "{}" in template and rng.random() < 0.55:
                fragments = [
                    rng.choice(clauses[topic]["support"]),
                    rng.choice(clauses[topic]["foil"]).replace("{}", "{other}"),
                ]
                rng.shuffle(fragments)
                template = " ".join(fragments)
                if roles and rng.random() < 0.3:
                    template = rng.choice(clauses[topic]["foil"]).replace(
                        "{}", "{other}"
                    )
                elif roles and rng.random() < 0.3:
                    template = template.replace("{other}", "{same}")

            if (
                average
                and "{}" in template
                and "{other}" not in template
                and "{same}" not in template
                and rng.random() < 0.22
            ):
                # Vary the carrier independently of both the topic and the fact.
                template = rng.choice(
                    [
                        "The listing shows {}.",
                        "According to the guide, {}.",
                        "The entry says {}.",
                        "The instructions specify {}.",
                        "This time choose {}.",
                        "It is {} today.",
                        "Please use {} for this request.",
                    ]
                )
            plans.append((topic, template, value, other))
        lexical_only = regularize and kind == "bert" and rng.random() < 0.30
        idx = torch.cat(
            [c[torch.randint(len(c), (6,), device=device)] for c in choices]
        )
        losses = []
        for swap in range(2 if paired else 1):
            texts = []
            gold = {}
            spans = {}
            for topic, template, first, second in plans:
                value, other = (second, first) if swap else (first, second)
                text = template.format(value, other=other, same=value)
                if "{}" in template:
                    # If a foil uses the same value, supervise the intended occurrence.
                    start = len(
                        template.split("{}", 1)[0].format(other=other, same=value)
                    )
                    spans[topic] = span(reader, kind, text, value, start)
                    gold[topic] = value
                texts.append(text)
            bank = reader.bank(texts, cache, lexical_only)
            logp, la = reader.read(F.dropout(x[idx], 0.10, True), bank)
            y = torch.tensor(
                [ANSWERS.index(gold.get(t, "unknown")) for t in TOPICS], device=device
            ).repeat_interleave(6)
            support = []
            for i, t in enumerate(TOPICS):
                inds = (
                    [bank.ranges[topics.index(t)][1] + j for j in spans[t]]
                    if t in gold
                    else [-1]
                )
                support.append(-la[i * 6 : (i + 1) * 6, inds].logsumexp(-1).mean())
            losses.append(F.nll_loss(logp, y) + 0.6 * torch.stack(support).mean())
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 2.0)
        opt.step()
        if average and step >= steps // 2 and step % 10 == 0:
            with torch.no_grad():
                for key, param in reader.named_parameters():
                    if param.requires_grad:
                        if key not in moving:
                            moving[key] = param.detach().clone()
                        else:
                            moving[key].lerp_(param, 0.025)
    if moving:
        with torch.no_grad():
            for key, param in reader.named_parameters():
                if key in moving:
                    param.copy_(moving[key])
    path = out / "reader.pt"
    torch.save(
        {
            "encoder": kind,
            "architecture": "span",
            "sentence": sentence,
            "semantic": semantic,
            "roles": roles,
            "answers": ANSWERS,
            "listener": saved["listener"],
            "weights": {
                k: v.cpu()
                for k, v in reader.state_dict().items()
                if not k.startswith("encoder.bert.")
            },
        },
        path,
    )
    (out / "fit.json").write_text(
        json.dumps(
            {
                "seed": 103,
                "paired": paired,
                "relations": relations,
                "lexical_dropout": regularize,
                "averaged": average,
                "steps": steps,
                "encoder": kind,
                "architecture": "span",
                "sentence": sentence,
                "semantic": semantic,
                "roles": roles,
                "weights": file_hash(path),
                "listener": saved["listener"],
                "learned_parameters": sum(
                    p.numel() for p in reader.parameters() if p.requires_grad
                ),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--encoder", choices=["bert", "gru"], default="bert")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--regularize", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--relations", action="store_true")
    p.add_argument("--sentence", action="store_true")
    p.add_argument("--semantic", action="store_true")
    p.add_argument("--roles", action="store_true")
    p.add_argument("--average", action="store_true")
    a = p.parse_args()
    train(
        a.audio,
        a.out,
        a.encoder,
        a.device,
        a.steps,
        a.regularize,
        a.paired,
        a.relations,
        a.sentence,
        a.semantic,
        a.roles,
        a.average,
    )
