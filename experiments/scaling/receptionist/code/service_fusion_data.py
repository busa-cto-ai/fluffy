"""Independently vary caller speech and source clocks for the final service contrast."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from src.admission import file_hash
from src.codec import FRAME, RATE, MimiCodec

from .callers import AcousticPolicy
from .corpus import DAYS, write_json
from .evidence import TextWorker
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .refine_voice import atomic_save
from .service_fusion import clock_tokens
from .telephone_eval import path_for
from .weekday_states import caller_tracks, load, summarize


def questions(split):
    services = (
        (
            ("visitors", "phone calls"),
            ("in-person visits", "telephone calls"),
            ("walk-in visitors", "callers"),
            ("people visiting", "people calling"),
        ),
        (
            ("visiting the office", "calling the office"),
            ("walk-ins", "phone enquiries"),
        ),
    )
    forms = (
        (
            (
                "For {s}, when does the office open on {d}?",
                "For {s}, when does the office close on {d}?",
            ),
            (
                "What are the office opening hours for {s} on {d}?",
                "What are the office closing hours for {s} on {d}?",
            ),
            (
                "On {d}, when does the office open for {s}?",
                "On {d}, when does the office close for {s}?",
            ),
        ),
        (
            (
                "When is the office open for {s} on {d}?",
                "When is the office closed for {s} on {d}?",
            ),
        ),
    )
    test = split == "test"
    voices = ("rms", "slt") if test else ("kal", "awb", "slt")
    for t, pair in enumerate(forms[test]):
        for j, words in enumerate(services[test]):
            for v, voice in enumerate(voices):
                for f in range(2):
                    day = (v + t + j + f) % 5
                    for s in range(2):
                        yield (
                            voice,
                            pair[f].format(s=words[s], d=DAYS[day]),
                            [s, f, day],
                        )


def documents(split):
    rng = random.Random("service-fusion-01/" + split)
    sets = (
        (
            ("Visitor hours", "Walk-in visitors", "In-person visits"),
            ("Telephone hours", "Phone calls", "Phone assistance"),
        ),
        (
            ("Visitor reception", "Visiting hours"),
            ("Telephone enquiries", "Call center"),
        ),
    )
    test = split == "test"
    for i in range(64 if test else 320):
        roles = [0, 1] if i % 4 < 2 else [i % 2]
        rng.shuffle(roles)
        prefix = rng.choice(("Weekdays", "Monday through Friday", "Monday to Friday"))
        lines, labels = [], torch.zeros(2, 2, dtype=torch.long)
        for j, role in enumerate(roles):
            title = rng.choice(sets[test][role])
            start, end = rng.randrange(6, 12), rng.randrange(13, 21)
            a, b = [
                f"{h:02d}:{rng.choice((5, 50) if test else (15, 30, 45)):02d}"
                for h in (start, end)
            ]
            line = rng.choice(
                (
                    f"{title}: {a} to {b}",
                    f"{title} from {a} until {b}",
                    f"{title} | {a}–{b}",
                )
            )
            lines.append(line)
            labels[role] = torch.tensor([2 * j + 1, 2 * j + 2])
        yield prefix + "\n" + "\n".join(lines), labels


def prepare(run, device):
    folder = run / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    listener = path_for(PARENT_RUN, "lexical")
    model = AcousticPolicy.from_weights(load(listener)).eval().to(device)
    codec = MimiCodec(device, weights=BASE / "mimi.safetensors")
    text = TextWorker("modern", device, directory=BASE / "modernbert")
    bank, manifest = {}, {}
    for split in ("train", "test"):
        rows = []
        for i, (voice, words, labels) in enumerate(questions(split)):
            path = folder / f"{split}-{i}.wav"
            write_wav(path, np.pad(speech(voice, words), (2 * FRAME, RATE // 2)))
            rows.append(
                {
                    "wav": path.name,
                    "text": words,
                    "voice": voice,
                    "labels": labels,
                    "sha256": file_hash(path),
                }
            )
        tracks, _ = caller_tracks(folder, rows, codec, device, 8)
        acoustic = summarize(tracks, model, device)
        tokens, membership, targets, texts = [], [], [], []
        for body, target in documents(split):
            x, _, offsets = text.encode(body, "Office visitor schedule")
            _, mask = clock_tokens(body, offsets)
            tokens.append(x)
            membership.append(mask)
            targets.append(target)
            texts.append(body)
        x = pad_sequence(tokens, batch_first=True)
        m = torch.zeros(len(x), 4, x.shape[1], dtype=torch.bool)
        for i, mask in enumerate(membership):
            m[i, : mask.shape[0], : mask.shape[1]] = mask
        bank[split] = {
            "speech": pad_sequence(acoustic, batch_first=True).half(),
            "lengths": torch.tensor([len(h) for h in acoustic]),
            "labels": torch.tensor([r["labels"] for r in rows]),
            "text": x,
            "tokens": torch.tensor([len(h) for h in tokens]),
            "clocks": m,
            "targets": torch.stack(targets),
        }
        manifest[split] = {"english_calls": rows, "passages": texts}
    if {r["text"] for r in manifest["train"]["english_calls"]} & {
        r["text"] for r in manifest["test"]["english_calls"]
    } or set(manifest["train"]["passages"]) & set(manifest["test"]["passages"]):
        raise ValueError("Train/test overlap")
    manifest["weights"] = {
        str(p): file_hash(p)
        for p in (
            listener,
            BASE / "mimi.safetensors",
            BASE / "modernbert/model.safetensors",
        )
    }
    write_json(run / "inputs.json", manifest)
    atomic_save(bank, run / "features.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    prepare(args.run, args.device)
