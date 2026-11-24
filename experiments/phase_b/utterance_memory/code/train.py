"""Train the bounded summary and the projection into the frozen query decoder."""

import argparse
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.owned_duplex.code.model import FRAME, features
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.phase_b.request_context.code.panel import CANDIDATE
from experiments.runs import new_run_path

from .model import UtterancePolicy
from .voices import SPLIT, frames, prompts

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/curriculum.json"


def examples(spec, cross_voice):
    rows = []

    @lru_cache(None)
    def audio(voice, text):
        return utterance(text, voice)

    def add(pcm, intent, identity):
        for speed, gain in ((1, 1), (0.88, 0.65), (1.13, 1.15)):
            raw = (
                F.interpolate(
                    pcm.reshape(1, 1, -1).float(),
                    scale_factor=float(speed),
                    mode="linear",
                    align_corners=False,
                ).flatten()
                * gain
            )
            raw = F.pad(raw, (0, -len(raw) % FRAME)).view(-1, FRAME)
            voiced = raw.square().mean(-1) > 90**2
            start = int(voiced.nonzero()[0])
            rows.append((features(raw[start:]), voiced[start:], intent, identity))

    for voice in spec["train_voices"]:
        for text in spec["other"]:
            add(audio(voice, text), 0, 0)
        for i, name in enumerate(spec["names"], 1):
            for category, wanted in (("requests", 1), ("mentions", 0)):
                for text in spec[category]:
                    add(audio(voice, text.format(name)), wanted, i)
            for category, wanted in (("request_prefix", 1), ("mention_prefix", 0)):
                for prefix in spec[category]:
                    for shared in spec["shared"]:
                        cue = torch.cat([audio(voice, prefix), audio(voice, shared)])
                        if i == 1:
                            add(cue, wanted, 0)
                        add(torch.cat([cue, audio(voice, name)]), wanted, i)
        for i, name in enumerate(spec["names"], 1):
            add(audio(voice, name), 1, i)
    if cross_voice:
        for voice in SPLIT["train"]:
            common = frames(voice, "shared")
            for key, _, wanted, identity in prompts():
                fragment = frames(voice, key)
                add(fragment, wanted, identity)
                if "_prefix-" in key:
                    # Cross-splice names so speaker timbre cannot identify the shipment.
                    head = torch.cat([fragment, common])
                    add(head, wanted, 0)
                    for speaker in SPLIT["train"] + spec["train_voices"]:
                        for i, name in enumerate(spec["names"], 1):
                            add(torch.cat([head, audio(speaker, name)]), wanted, i)
    return rows


def train(out, steps, cross_voice):
    torch.manual_seed(412)
    rng = random.Random(412)
    torch.set_num_threads(2)
    base = torch.load(CANDIDATE, weights_only=True, map_location="cpu")
    model = UtterancePolicy(
        len(base["bank"]), base["segments"], base["hours"], base["minutes"]
    )
    missing, extra = model.load_state_dict(base["weights"], strict=False)
    assert not extra and all(k.startswith("intent.") for k in missing)
    model.requires_grad_(False).intent.requires_grad_(True)
    rows = examples(json.loads(DATA.read_text()), cross_voice)
    print(f"{len(rows)} synthetic training sequences", flush=True)
    optimizer = torch.optim.AdamW(model.intent.parameters(), lr=0.002)
    for step in range(steps):
        batch = rng.sample(rows, 32)
        frames, voiced, requests, names = zip(*batch)
        encoded = model.intent.observations(pad_sequence(frames, batch_first=True))
        active = pad_sequence(voiced, batch_first=True)
        pooled = encoded.masked_fill(~active[:, :, None], -torch.inf).amax(1)
        identity = torch.tensor(names)
        id_mask = identity > 0
        snapshot = model.intent.snapshot(pooled[id_mask])
        loss = (
            F.cross_entropy(model.intent.request(pooled), torch.tensor(requests))
            + F.cross_entropy(model.intent.identity(pooled), identity)
            + F.cross_entropy(
                model.query.argument_logits(snapshot, 1), identity[id_mask] - 1
            )
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save(
        dict(base, format="utterance-memory-v1", weights=model.state_dict()),
        out / "policy.pt",
    )
    report = {
        "seed": 412,
        "cross_voice": cross_voice,
        "steps": steps,
        "examples_with_augmentation": len(rows),
        "last_minibatch_loss": loss.item(),
        "trainable": sum(p.numel() for p in model.intent.parameters()),
        "base_sha256": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
        "curriculum_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--cross-voice", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train(args.out, args.steps, args.cross_voice)
