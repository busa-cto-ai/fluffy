"""Fit a verifier and evidence-conditioned decoder on six of nine hour/minute pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.phase_b.owned_duplex.code.model import FRAME, features
from experiments.phase_b.owned_duplex.code.replay import CHECKPOINT
from experiments.phase_b.owned_duplex.code.train import DATA as OLD_DATA
from experiments.phase_b.owned_duplex.code.train import acoustic_examples, utterance
from experiments.runs import new_run_path

from .model import TimePolicy, signature

DATA = Path(__file__).resolve().parents[1] / "data/split.json"


def build_units(split):
    frames = [torch.zeros(1, FRAME, dtype=torch.int16)]
    segments = {}
    start = 1
    for key, word in (
        {"prefix": "The departure time is"} | split["hours"] | split["minutes"]
    ).items():
        audio = utterance(word, "slt")
        segments[key] = list(range(start, start + len(audio)))
        frames.append(audio)
        start += len(audio)
    return torch.cat(frames), segments


def verifier_data(split, voices):
    xs, ys = [], []
    for voice in voices:
        negatives = (
            split["training_negatives"]
            if voice not in ("nova", "echo")
            else ["hello", "thanks"]
        )
        for word in ["alpha", "bravo", *negatives]:
            pcm = utterance(word, voice).flatten().float()
            for rate in (0.8, 1.0, 1.2):
                audio = F.interpolate(
                    pcm[None, None],
                    scale_factor=rate,
                    mode="linear",
                    align_corners=False,
                ).flatten()
                for offset in (0, 420):
                    data = F.pad(audio, (offset, -(offset + len(audio)) % FRAME)).view(
                        -1, FRAME
                    )
                    for gain in (0.35, 0.8, 1.4):
                        xs.append(signature(features(data * gain)))
                        ys.append({"alpha": 1, "bravo": 2}.get(word, 0))
    return torch.stack(xs), torch.tensor(ys)


def train(out):
    torch.manual_seed(83)
    torch.set_num_threads(3)
    split = json.loads(DATA.read_text())
    old = json.loads(OLD_DATA.read_text())
    bank, segments = build_units(split)
    hours, minutes = list(split["hours"]), list(split["minutes"])
    model = TimePolicy(len(bank), segments, hours, minutes)
    base = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["weights"]
    # Keep the independently trained causal core, gate and constrained query decoder.
    for name in ("input_proj", "temporal", "gate", "query"):
        module = getattr(model, name)
        module.load_state_dict(
            {
                k.removeprefix(name + "."): v
                for k, v in base.items()
                if k.startswith(name + ".")
            }
        )
    with torch.no_grad():
        model.position.copy_(base["position"])
        n = min(len(bank), len(base["audio.weight"]))
        model.audio.weight[:n].copy_(base["audio.weight"][:n])

    x, y = verifier_data(split, old["train_voices"])
    groups = [(y == i).nonzero().flatten() for i in range(3)]
    opt = torch.optim.AdamW(model.verifier.parameters(), lr=0.001)
    for _ in range(320):
        ids = torch.cat([g[torch.randint(len(g), (24,))] for g in groups])
        loss = F.cross_entropy(model.verifier(x[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()

    windows, _ = acoustic_examples(old)
    with torch.no_grad():
        states = torch.cat(
            [
                model.core(w, torch.zeros(w.shape[:2], dtype=torch.long))
                for w in windows.split(64)
            ]
        )
    paths = {
        t: segments["prefix"] + segments[t[:2]] + segments[t[3:]]
        for t in split["train_times"]
    }
    examples = []
    for t, path in paths.items():
        boundaries = [
            0,
            len(segments["prefix"]),
            len(segments["prefix"]) + len(segments[t[:2]]),
        ]
        for i in [*range(len(path) + 1), *(boundaries * 12)]:
            examples.append(
                (t, path[i - 1] if i else 0, path[i] if i < len(path) else 0)
            )
    examples.extend([("", i, 0) for i in range(len(bank))])
    inputs = torch.stack([model.tokenize(t) for t, _, _ in examples])
    prev = torch.tensor([p for _, p, _ in examples])
    target = torch.tensor([y for _, _, y in examples])
    opt = torch.optim.AdamW(
        [
            p
            for b in (
                model.words,
                model.encoder,
                model.cross,
                model.mix,
                model.speech,
                model.slot_query,
            )
            for p in b.parameters()
        ],
        lr=0.003,
    )
    for _ in range(650):
        idx = torch.randint(len(inputs), (128,))
        memory, mask = model.evidence(inputs[idx])
        h = states[torch.randint(len(states), (len(idx),))]
        logits = model.output(h, prev[idx], memory, mask)
        loss = F.cross_entropy(logits, target[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    ckpt = {
        "format": "composed-times-v1",
        "weights": model.state_dict(),
        "bank": bank,
        "segments": segments,
        "hours": hours,
        "minutes": minutes,
        "paths": [paths["09:15"], paths["14:30"]],
    }
    torch.save(ckpt, out / "policy.pt")
    report = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "unit_count": len(bank),
        "seed": 83,
        "training_times": list(paths),
        "base_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "verifier_examples": len(y),
        "final_frame_loss": float(loss.detach()),
    }
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    train(out)
