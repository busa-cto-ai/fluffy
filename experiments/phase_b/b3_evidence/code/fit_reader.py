"""Fit matched acoustic/text interventions. Reserve all confirmation wordings from fitting."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .data import ANSWERS, INTENTS, NOTES, ROOT, TOPICS
from .reader import GroundedReader


def train(data, out, encoder, steps, device, varied):
    torch.manual_seed(89)
    rng = random.Random(89)
    states = torch.load(data / "train-states.pt", weights_only=True)
    if states["listener"] != file_hash(data / "questions.pt"):
        raise ValueError("Acoustic state/checkpoint mismatch")
    out.mkdir(parents=True, exist_ok=False)
    x = states["states"].to(device)
    ids = states["labels"].to(device)
    examples = [torch.where(ids == INTENTS.index(t))[0] for t in TOPICS]
    reader = GroundedReader(encoder).to(device)
    opt = torch.optim.AdamW(
        (p for p in reader.parameters() if p.requires_grad), lr=0.0015
    )
    cache = {} if encoder == "bert" else None
    extra = json.loads((ROOT / "data/varied.json").read_text()) if varied else {}
    for step in range(steps):
        topics = rng.sample(
            TOPICS, rng.choices([0, 1, 2], weights=[0.08, 0.24, 0.68])[0]
        )
        texts = []
        truth = ["unknown"] * len(TOPICS)
        for topic in topics:
            spec = NOTES[topic]
            value = rng.choice(spec["values"])
            other = next(v for v in spec["values"] if v != value)
            texts.append(
                rng.choice(spec["train"] + extra.get(topic, [])).format(
                    value, other=other
                )
            )
            truth[TOPICS.index(topic)] = value
        bank = reader.bank(texts, cache)
        ix = torch.cat(
            [idx[torch.randint(len(idx), (8,), device=device)] for idx in examples]
        )
        y = torch.tensor(
            [ANSWERS.index(v) for v in truth], device=device
        ).repeat_interleave(8)
        pred = reader(F.dropout(x[ix], 0.12, True), bank)
        loss = F.cross_entropy(pred, y)
        if varied and bank is not None:
            # Supervise supporting excerpt (or null row) without giving its position to inference.
            q = reader.read.q(reader.audio(x[ix]))
            scores = q @ bank.k.T / bank.k.size(-1) ** 0.5
            group_scores = torch.stack(
                [scores[:, a:b].logsumexp(-1) for _, a, b in bank.ranges], dim=-1
            )
            groups = torch.tensor(
                [topics.index(t) if t in topics else len(topics) for t in TOPICS],
                device=device,
            )
            loss = loss + 0.35 * F.cross_entropy(
                group_scores, groups.repeat_interleave(8)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 2.0)
        opt.step()
    ckpt = out / "reader.pt"
    torch.save(
        {
            "encoder": encoder,
            "weights": {
                k: v.cpu()
                for k, v in reader.state_dict().items()
                if not k.startswith("encoder.bert.")
            },
            "listener": states["listener"],
            "answers": ANSWERS,
        },
        ckpt,
    )
    (out / "fit.json").write_text(
        json.dumps(
            {
                "seed": 89,
                "steps": steps,
                "encoder": encoder,
                "listener": states["listener"],
                "learned_parameters": sum(
                    p.numel() for p in reader.parameters() if p.requires_grad
                ),
                "weights": file_hash(ckpt),
                "final_minibatch_loss": float(loss.detach()),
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
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--device", default="cuda")
    p.add_argument("--varied", action="store_true")
    a = p.parse_args()
    train(a.audio, a.out, a.encoder, a.steps, a.device, a.varied)
