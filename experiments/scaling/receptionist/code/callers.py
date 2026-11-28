"""Render disjoint English caller panels and fit a causal speech encoder from Mimi frames."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from experiments.phase_b.b2_duplex.code.listener import features
from src.admission import file_hash
from src.codec import FRAME, RATE, MimiCodec

from .admission import verify_rows
from .corpus import DAYS, FIELDS, SERVICES, SPLITS, WORK, questions, write_json


def recordings(split):
    root = WORK / "callers" / split
    root.mkdir(parents=True, exist_ok=True)

    def render(row):
        pcm = np.pad(speech(row["speaker"], row["text"]), (FRAME * 2, RATE // 2))
        path = root / (row["id"] + ".wav")
        write_wav(path, pcm)
        return {**row, "wav": path.name, "language": "en", "sha256": file_hash(path)}

    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(render, questions(split)))
    write_json(root / "manifest.json", rows)


def encode(split, codec):
    import wave

    root = WORK / "callers" / split
    rows = json.loads((root / "manifest.json").read_text())
    verify_rows(split, "input", rows)
    if split == "train-extra":
        from .more_callers import extra_rows

        expected = list(extra_rows())
    else:
        expected = list(questions(split))
    assert all(
        all(row[k] == v for k, v in ref.items())
        for row, ref in zip(rows, expected, strict=True)
    )
    tracks, labels = [], []
    for offset in range(0, len(rows), 8):
        signals = []
        for row in rows[offset : offset + 8]:
            assert row["language"] == "en" and row["split"] == split
            path = root / row["wav"]
            assert file_hash(path) == row["sha256"]
            with wave.open(str(path)) as wav:
                assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (
                    RATE,
                    2,
                    1,
                )
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            signals.append(torch.from_numpy(pcm.astype(np.float32) / 32768))
            labels.append([row["site"], row["day"], row["field"]])
        batch = pad_sequence(signals, batch_first=True).to(codec.device)
        batch = F.pad(batch, (0, (-batch.size(1)) % FRAME))
        with torch.inference_mode():
            codes = codec.model.encode(batch[:, None])
            states = features(codec, codes).float().cpu()
        for signal, state in zip(signals, states, strict=True):
            tracks.append(state[: (len(signal) + FRAME - 1) // FRAME].clone())
    torch.save(
        {
            "tracks": tracks,
            "labels": torch.tensor(labels),
            "manifest": file_hash(root / "manifest.json"),
        },
        root / "features.pt",
    )


class WeekdaySpotter(nn.Module):
    """Score each weekday from five consecutive projected Mimi frames."""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(width, 64)
        self.context = nn.Conv1d(64, 64, 5)
        self.classify = nn.Linear(64, len(DAYS))

    def frames(self, x, lengths):
        z = F.gelu(self.project(x)).transpose(1, 2)
        z = self.context(F.pad(z, (4, 0))).transpose(1, 2)
        logits = self.classify(F.gelu(z))
        padding = torch.arange(x.size(1), device=x.device) >= lengths[:, None]
        return logits.masked_fill(padding[:, :, None], -torch.inf)

    def forward(self, x, lengths):
        return self.frames(x, lengths).logsumexp(1)


class HoursReadout(nn.Module):
    """Recognize a request for the complete schedule from valid causal speech states."""

    def __init__(self, width):
        super().__init__()
        self.pool = nn.Linear(width, 1, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, states, lengths):
        mask = torch.arange(states.size(1), device=states.device) >= lengths[:, None]
        attention = (
            self.pool(states).squeeze(-1).masked_fill(mask, -torch.inf).softmax(1)
        )
        return self.classifier((attention[:, None] @ states).squeeze(1))


class AcousticPolicy(nn.Module):
    """Causal speech stack with learned attention pooling over the current utterance."""

    def __init__(self, width=192, *, weekday_spotter=False, hours=False):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, width))
        self.position = nn.Embedding(256, width)
        block = nn.TransformerEncoderLayer(
            width,
            4,
            4 * width,
            dropout=0.08,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(block, 3, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.pool = nn.Linear(width, 3)
        self.heads = nn.ModuleList(
            nn.Linear(width, n) for n in (len(SERVICES), len(DAYS), len(FIELDS))
        )
        self.weekday_spotter = WeekdaySpotter(width) if weekday_spotter else None
        self.hours = HoursReadout(width) if hours else None

    @classmethod
    def from_weights(cls, weights):
        model = cls(
            weekday_spotter=any(k.startswith("weekday_spotter.") for k in weights),
            hours=any(k.startswith("hours.") for k in weights),
        )
        model.load_state_dict(weights)
        return model

    def states(self, x):
        return self.temporal_states(self.input(x))

    def temporal_states(self, projected):
        t = torch.arange(projected.size(1), device=projected.device)
        hidden = projected + 0.1 * self.position(t)[None]
        return self.norm(
            self.temporal(hidden, mask=t[:, None] < t[None, :], is_causal=True)
        )

    def readout(self, hidden, lengths):
        t = torch.arange(hidden.size(1), device=hidden.device)
        score = self.pool(hidden).masked_fill(
            t[None, :, None] >= lengths[:, None, None], -torch.inf
        )
        summary = score.softmax(1).transpose(1, 2) @ hidden
        return [head(summary[:, i]) for i, head in enumerate(self.heads)]

    def analyze(self, x, lengths):
        projected = self.input(x)
        hidden = self.temporal_states(projected)
        slots = self.readout(hidden, lengths)
        if self.hours is not None:
            fields = slots[2]
            combined = fields.amax(1, keepdim=True) + self.hours(hidden, lengths)
            slots[2] = torch.cat((fields, combined), dim=1)
        if self.weekday_spotter is not None:
            slots[1] = self.weekday_spotter(projected, lengths)
        return slots, hidden

    def forward(self, x, lengths):
        return self.analyze(x, lengths)[0]


def load_data(split, device):
    root = WORK / "callers" / split
    data = torch.load(root / "features.pt", weights_only=True, map_location="cpu")
    assert data["manifest"] == file_hash(root / "manifest.json")
    return (
        pad_sequence(data["tracks"], batch_first=True).to(device),
        torch.tensor([len(x) for x in data["tracks"]], device=device),
        data["labels"].to(device),
    )


def training_transcripts(splits, device):
    transcripts = []
    for split in splits:
        if split not in ("train", "train-extra"):
            raise ValueError("CTC supervision must use training recordings")
        rows = json.loads((WORK / "callers" / split / "manifest.json").read_text())
        transcripts.extend(
            re.findall(r"[a-z]+(?:'[a-z]+)?", r["text"].lower()) for r in rows
        )
    vocabulary = sorted({word for sentence in transcripts for word in sentence})
    ids = {w: i + 1 for i, w in enumerate(vocabulary)}  # Zero is the CTC blank.
    targets = [torch.tensor([ids[w] for w in text]) for text in transcripts]
    return (
        pad_sequence(targets, batch_first=True).to(device),
        torch.tensor([len(t) for t in targets], device=device),
        vocabulary,
    )


def fit(out, device, extra=False, ctc=False):
    torch.manual_seed(173)
    x, l, y = load_data("train", device)
    if extra:
        x2, l2, y2 = load_data("train-extra", device)
        width = max(x.size(1), x2.size(1))
        x = torch.cat(
            [
                F.pad(x, (0, 0, 0, width - x.size(1))),
                F.pad(x2, (0, 0, 0, width - x2.size(1))),
            ]
        )
        l = torch.cat([l, l2])
        y = torch.cat([y, y2])
    vx, vl, vy = load_data("development", device)
    model = AcousticPolicy().to(device)
    parameters = list(model.parameters())
    if ctc:
        targets, target_lengths, vocabulary = training_transcripts(
            ("train", "train-extra") if extra else ("train",), device
        )
        if len(y) != len(targets) or (target_lengths > l).any():
            raise ValueError("Misaligned caller transcripts")
        with torch.random.fork_rng(devices=[]):
            ctc_head = nn.Linear(
                model.norm.normalized_shape[0], len(vocabulary) + 1
            ).to(device)
        parameters.extend(ctc_head.parameters())
    opt = torch.optim.AdamW(parameters, lr=0.00045)
    out.mkdir(parents=True, exist_ok=False)
    best = -1
    history = []
    for step in range(1, 1001):
        i = torch.randint(len(y), (48,), device=device)
        model.train()
        signals = F.dropout(x[i], 0.12, True)
        hidden = model.states(signals)
        outputs = model.readout(hidden, l[i])
        loss = sum(F.cross_entropy(p, y[i, j]) for j, p in enumerate(outputs))
        if ctc:
            acoustic_log_probs = (
                ctc_head(hidden).log_softmax(-1).transpose(0, 1).contiguous()
            )
            loss = loss + 0.35 * F.ctc_loss(
                acoustic_log_probs, targets[i], l[i], target_lengths[i]
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        opt.step()
        if step % 100 == 0:
            model.eval()
            with torch.inference_mode():
                pred = torch.cat(
                    [
                        torch.stack([p.argmax(-1) for p in model(a, b)], 1)
                        for a, b in zip(vx.split(32), vl.split(32), strict=True)
                    ]
                )
            correct = pred.eq(vy)
            count = int(correct.all(1).sum())
            row = {
                "step": step,
                "all": count,
                "total": len(vy),
                "per_slot": correct.sum(0).tolist(),
            }
            history.append(row)
            print(row, flush=True)
            if count > best:
                best = count
                torch.save(model.state_dict(), out / "listener.pt")
    write_json(out / "listener-fit.json", history)
    if ctc:
        write_json(
            out / "ctc-training.json",
            {
                "seed": 173,
                "steps": 1000,
                "word_ctc_weight": 0.35,
                "training_recordings": len(y),
                "training_vocabulary": vocabulary,
                "blank_id": 0,
                "training_manifests": {
                    s: file_hash(WORK / "callers" / s / "manifest.json")
                    for s in (("train", "train-extra") if extra else ("train",))
                },
                "inference": "AcousticPolicy state_dict only. The CTC head is discarded.",
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["render", "encode", "fit"])
    p.add_argument("--device", default="cuda")
    from pathlib import Path

    p.add_argument("--out", type=Path)
    p.add_argument("--extra", action="store_true")
    p.add_argument(
        "--ctc",
        action="store_true",
        help="Use training transcripts as auxiliary frame-level supervision for the listener.",
    )
    args = p.parse_args()
    if args.command == "fit":
        fit(args.out, args.device, args.extra, args.ctc)
    elif args.command == "render":
        for split in SPLITS:
            recordings(split)
    else:
        codec = MimiCodec(
            args.device, weights=Path("models/weights/b4-handbook-v1/mimi.safetensors")
        )
        for split in ("train-extra",) if args.extra else SPLITS:
            encode(split, codec)
