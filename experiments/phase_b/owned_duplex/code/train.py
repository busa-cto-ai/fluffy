"""Train a closed-vocabulary speech policy and frame decoder entirely from scratch."""

import argparse
import json
import random
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.runs import new_run_path

from .model import FRAME, IDS, RATE, WINDOW, Policy, features, record_tokens

DATA = Path(__file__).resolve().parents[1] / "data/curriculum.json"


def utterance(text, voice):
    path = DATA.parent / "voices" / voice / f"{text}.wav"
    if voice in ("echo", "nova", "alloy"):
        with wave.open(str(path)) as f:
            if f.getparams()[:3] != (1, 2, RATE):
                raise ValueError(f"Expected mono 24 kHz PCM16 at {path}")
            raw = f.readframes(f.getnframes())
    else:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"flite=text={text}:voice={voice}",
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
    pcm = np.frombuffer(raw, dtype="<i2")
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 100)
    pcm = pcm[max(0, active[0] - 160) : active[-1] + 161]
    return torch.from_numpy(np.pad(pcm, (0, -len(pcm) % FRAME)).copy()).view(-1, FRAME)


def build_audio(data):
    # Unit zero is silence/end. Every other symbol decodes to exactly one 40 ms frame.
    frames = [torch.zeros(1, FRAME, dtype=torch.int16)]
    paths = []
    cursor = 1
    for _, phrase in data["facts"]:
        sound = utterance(phrase, data["output_voice"])
        frames.append(sound)
        paths.append(list(range(cursor, cursor + len(sound))))
        cursor += len(sound)
    return torch.cat(frames), paths


def acoustic_examples(data):
    windows, labels = [], []
    silence = torch.zeros(WINDOW - 1, 120)
    for voice in data["train_voices"]:
        prior_utterance = features(utterance("bravo", voice))
        for word, code in data["commands"]:
            pcm = utterance(word, voice)
            for speed in (0.86, 1.0, 1.12):
                raw = F.interpolate(
                    pcm.flatten()[None, None].float(),
                    scale_factor=speed,
                    mode="linear",
                    align_corners=False,
                ).flatten()
                raw = F.pad(raw, (0, -len(raw) % FRAME)).view(-1, FRAME)
                for gain in (0.45, 1.0):
                    obs = features(raw * gain)
                    # Train recovery when the trailing window still contains a previous request.
                    lead = silence.clone()
                    if gain < 1:
                        prior = prior_utterance[: WINDOW - 6]
                        lead[-len(prior) - 4 : -4] = prior
                    sequence = torch.cat([lead, obs, torch.zeros(12, 120)])
                    samples = sequence.unfold(0, WINDOW, 1).transpose(1, 2)
                    n = len(raw)
                    target = torch.zeros(len(samples), dtype=torch.long)
                    if code is not None:
                        target[n : n + 10] = 1 + IDS.index(code)
                    windows.append(samples)
                    labels.append(target)
            prior_utterance = features(pcm)
    return torch.cat(windows), torch.cat(labels)


def train(out):
    torch.manual_seed(63)
    random.seed(63)
    torch.set_num_threads(3)
    data = json.loads(DATA.read_text())
    bank, paths = build_audio(data)
    model = Policy(len(bank))
    x, y = acoustic_examples(data)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    groups = [torch.where(y == i)[0] for i in range(3)]
    for _ in range(380):
        idx = torch.cat([g[torch.randint(len(g), (16,))] for g in groups])
        prev = torch.randint(len(bank), (len(idx), WINDOW))
        h = model.core(x[idx], prev)
        target = y[idx]
        pos = target > 0
        loss = F.cross_entropy(model.gate(h), pos.long())
        loss += F.cross_entropy(model.query.argument_logits(h[pos], 1), target[pos] - 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("Acoustic gate and snapshot decoder fitted", flush=True)
    with torch.no_grad():
        # Sample detached policy states so wording and order ID cannot predict the fact.
        states = torch.cat(
            [
                model.core(part, torch.zeros(part.shape[:2], dtype=torch.long))
                for part in x.split(64)
            ]
        )
    # Freeze the shared state and acoustic unit embeddings for the evidence pilot.
    params = [
        p
        for block in (model.words, model.encoder, model.cross, model.mix, model.speech)
        for p in block.parameters()
    ]
    opt = torch.optim.AdamW(params, lr=0.003)
    for _ in range(400):
        tokens, last, targets = [], [], []
        for i in range(96):
            fact = random.randrange(2)
            path = paths[fact]
            step = 0 if i % 4 == 0 else random.randrange(len(path) + 1)
            empty = i % 9 == 0
            text = (
                ""
                if empty
                else random.choice(data["templates"]).format(data["facts"][fact][0])
            )
            tokens.append(record_tokens(text))
            last.append(0 if step == 0 else path[step - 1])
            targets.append(0 if empty or step == len(path) else path[step])
        memory, pad = model.evidence(torch.stack(tokens))
        logits = model.output(
            states[torch.randint(len(states), (len(last),))],
            torch.tensor(last),
            memory,
            pad,
        )
        loss = F.cross_entropy(logits, torch.tensor(targets))
        opt.zero_grad()
        loss.backward()
        opt.step()
    report = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": 63,
        "acoustic_windows": len(x),
        "waveform_units": len(bank),
        "train_voices": data["train_voices"],
        "acoustic_steps": 380,
        "evidence_speech_steps": 400,
        "final_frame_loss": float(loss.detach()),
        "torch": torch.__version__,
    }
    torch.save(
        {"weights": model.state_dict(), "bank": bank, "paths": paths}, out / "policy.pt"
    )
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    train(out)
