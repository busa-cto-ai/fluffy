"""Train the bounded English listener from split-admitted waveforms on the laptop."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import Admission, file_hash
from src.codec import FRAME, MimiCodec

from .listener import LABELS, QUIET_TICKS, RMS_GATE, Listener, features


def extract(codec, root, split, rng, vocabulary=LABELS, *, contextual=False):
    rows = list(map(json.loads, (root / "manifest.jsonl").read_text().splitlines()))
    audio, labels, boundaries = [], [], []
    previous = None
    admission = Admission()
    repeats = 8 if split == "train" else 1
    for row in rows:
        admission.source(root, row, {"input"}, {split})
        with wave.open(str(root / row["wav"])) as wav:
            pcm = (
                np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
                    np.float32
                )
                / 32768
            )
        for k in range(repeats):
            speed, gain = (
                (rng.uniform(0.80, 1.22), rng.uniform(0.4, 1.35)) if k else (1, 1)
            )
            signal = (
                np.interp(np.arange(0, len(pcm), speed), np.arange(len(pcm)), pcm)
                * gain
            )
            signal = np.pad(
                signal, (int(rng.integers(0, FRAME)) if k else 0, FRAME * QUIET_TICKS)
            )
            if k:
                signal += rng.normal(0, rng.uniform(0, 0.002), len(signal))
            boundary = 0
            if contextual and previous is not None and k % 2:
                gap = int(rng.integers(6, 15)) * FRAME
                prefix = np.concatenate([previous, np.zeros(gap)])
                boundary = len(prefix) // FRAME
                signal = np.concatenate([prefix, signal])
            boundaries.append(boundary)
            audio.append(torch.tensor(signal, dtype=torch.float32))
            labels.append(vocabulary.index(row["target"]))
        previous = pcm
    samples = []
    with torch.no_grad():
        for i in range(0, len(audio), 12):
            batch = pad_sequence(audio[i : i + 12], batch_first=True).to(codec.device)
            batch = F.pad(batch, (0, (-batch.shape[1]) % FRAME))
            codes = codec.model.encode(batch[:, None])
            tracks = features(codec, codes)
            for x, track, boundary in zip(
                batch, tracks, boundaries[i : i + len(batch)], strict=True
            ):
                active = (
                    torch.where(
                        x.reshape(-1, FRAME)[boundary:].square().mean(-1).sqrt()
                        >= RMS_GATE
                    )[0]
                    + boundary
                )
                if not len(active):
                    raise ValueError("Silent training example")
                samples.append(
                    track[
                        max(0, int(active[0]) - 2) : int(active[-1]) + 1 + QUIET_TICKS
                    ].clone()
                )
    return (
        pad_sequence(samples, batch_first=True),
        torch.tensor([len(s) for s in samples], device=codec.device),
        torch.tensor(labels, device=codec.device),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(57)
    torch.manual_seed(57)
    codec = MimiCodec(a.device)
    x, n, y = extract(codec, a.data / "train", "train", rng)
    model = Listener(x.shape[-1]).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(400):
        idx = torch.randint(len(y), (64,), device=a.device)
        data = x[idx]
        data = F.dropout(data, 0.10, training=True)
        loss = F.cross_entropy(model(data, n[idx]), y[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    path = a.out / "listener.pt"
    torch.save(
        {"inputs": x.shape[-1], "weights": model.state_dict(), "labels": LABELS}, path
    )
    with torch.no_grad():
        xt, nt, yt = extract(codec, a.data / "test", "test", rng)
        pred = model(xt, nt).argmax(1)
        report = {
            "seed": 57,
            "steps": 400,
            "train_wavs": len(y) // 8,
            "augmented_examples": len(y),
            "input_width": x.shape[-1],
            "checkpoint_sha256": file_hash(path),
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_correct": int((model(x, n).argmax(1) == y).sum()),
            "heldout_correct": int((pred == yt).sum()),
            "heldout_target": yt.tolist(),
            "heldout_prediction": pred.tolist(),
            "labels": LABELS,
        }
        (a.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report, flush=True)


if __name__ == "__main__":
    main()
