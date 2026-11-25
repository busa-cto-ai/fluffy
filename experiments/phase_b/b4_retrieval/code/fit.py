"""Train from the B3 TRAIN acoustic states and synthetic English candidate descriptions."""

import argparse
import json
import random

import torch
from torch.nn import functional as F

from experiments.phase_b.b3_evidence.code.data import INTENTS
from src.admission import file_hash
from src.evidence import PassageEncoder
from src.query import BOS, EOS

from .policy import AUDIO, ROOT, WEIGHTS, Policy, describe


def fit(out):
    torch.manual_seed(151)
    rng = random.Random(151)
    training = json.loads((ROOT / "data/training.json").read_text())
    saved = torch.load(AUDIO / "train-states.pt", weights_only=True, map_location="cpu")
    listener = torch.load(AUDIO / "questions.pt", weights_only=True, map_location="cpu")
    assert saved["listener"] == file_hash(AUDIO / "questions.pt")
    weights = listener["weights"]
    states = F.linear(
        saved["states"], weights["readout.weight"], weights["readout.bias"]
    ).softmax(-1)
    topics = list(training["topics"])
    pools = [states[saved["labels"] == INTENTS.index(t)] for t in topics]
    descriptions = []
    topic_ids = []
    current = []
    for i, spec in enumerate(training["topics"].values()):
        for title in spec["titles"]:
            for status in ("current", "archive"):
                for preview in training[status]:
                    descriptions.append((title, preview))
                    topic_ids.append(i)
                    current.append(status == "current")
    encoder = PassageEncoder(64).eval()
    encoded = describe(encoder, descriptions)
    policy = Policy(len(encoder.tokenizer))
    dense = [
        p for name, p in policy.named_parameters() if name != "edition_tokens.weight"
    ]
    opt = torch.optim.AdamW(
        [
            {"params": dense},
            {"params": policy.edition_tokens.parameters(), "lr": 0.035},
        ],
        lr=0.003,
    )
    for step in range(1000):
        topic = rng.randrange(len(topics))
        x = pools[topic][torch.randint(len(pools[topic]), (24,))]
        # Simulate uncertainty on new speakers without changing the target intent.
        noise = F.one_hot(torch.randint(6, (len(x),)), 6).float()
        mix = 0.35 * torch.rand(len(x), 1)
        x = (1 - mix) * x + mix * noise
        query = training["topics"][topics[topic]]["query"]
        context = policy.decoder.init(x)
        hidden = context
        last = torch.full((len(x),), BOS)
        losses = []
        for byte in [*query.encode(), EOS]:
            hidden = policy.decoder.cell(policy.decoder.tokens(last) + context, hidden)
            last = torch.full_like(last, byte)
            losses.append(F.cross_entropy(policy.decoder.out(hidden), last))
        pool = [
            i
            for i in range(len(descriptions))
            if topic_ids[i] != topic or not current[i]
        ]
        rows = rng.sample(pool, rng.randint(1, 4))
        target = len(rows)
        if rng.random() < 0.78:
            target = rng.randrange(len(rows) + 1)
            rows.insert(
                target,
                rng.choice(
                    [
                        i
                        for i in range(len(descriptions))
                        if topic_ids[i] == topic and current[i]
                    ]
                ),
            )
        scores = policy.scores(x, encoded.take(rows))
        relevance, edition = policy.relevance(x, encoded.take(rows))
        topic_targets = torch.tensor([topic_ids[i] == topic for i in rows]).float()
        edition_targets = torch.tensor([current[i] for i in rows]).float()
        attribute_loss = F.binary_cross_entropy_with_logits(
            relevance, topic_targets.expand_as(relevance)
        ) + F.binary_cross_entropy_with_logits(edition, edition_targets)
        loss = (
            attribute_loss
            + torch.stack(losses).mean()
            + F.cross_entropy(scores, torch.full((len(x),), target))
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    out.parent.mkdir(parents=True, exist_ok=False)
    torch.save({"weights": policy.state_dict(), "listener": saved["listener"]}, out)
    (out.parent / "fit.json").write_text(
        json.dumps(
            {
                "updates": step + 1,
                "seed": 151,
                "trainable_parameters": sum(p.numel() for p in policy.parameters()),
                "listener": saved["listener"],
                "states_manifest": saved["manifest"],
                "curriculum": file_hash(ROOT / "data/training.json"),
                "checkpoint": file_hash(out),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WEIGHTS)
    fit(p.parse_args().out)
