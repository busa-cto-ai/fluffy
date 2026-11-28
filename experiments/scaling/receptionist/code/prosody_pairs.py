"""Measure terminal intonation on held-out questions and statements with identical words."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash

from .corpus import WORK, inventory, write_json
from .measure import acoustic
from .teacher import RATE, VOICE, aligned_voice, phone_ids
from .timing_data import scripts
from .voice_text import reply


def prompts(panel="original"):
    if panel == "confirmations":
        starts = (
            "You can confirm",
            "I can repeat",
            "We did check",
            "You didn't catch",
            "You mean",
            "You did say",
            "I can check",
            "You heard",
        )
        endings = (
            "the time for the appointment",
            "the room number",
            "the day you gave me",
            "the number you heard",
            "the last part",
            "the information",
            "the day we meet",
            "the appointment time",
        )
        return [f"{start} {end}" for start in starts for end in endings]
    if panel != "original":
        raise ValueError(f"Unknown pitch panel: {panel}")
    statements = [
        "You can repeat the number",
        "We can meet at the front desk",
        "You heard the time",
        "That was the room",
        "You can take the elevator",
        "The appointment is convenient",
    ]
    for i, value in enumerate(
        random.Random(513).sample(inventory("development", "room"), 6)
    ):
        number = reply(2, value).removeprefix("Please use room ").rstrip(".")
        statements.append(("I heard room " if i % 2 else "That was room ") + number)
    return statements


def render(out, panel="original"):
    out.mkdir(parents=True, exist_ok=False)
    session, model = aligned_voice()
    style = model.get_voice_style(VOICE)
    lexicon = json.loads((WORK / "speech/train-rich/lexicon.json").read_text())
    training = {
        r["text"]
        for split in ("train", "train-rich")
        for r in json.loads((WORK / "speech" / split / "manifest.json").read_text())
    }
    training.update(row["text"] for row in scripts())
    rows = []
    for i, words in enumerate(prompts(panel)):
        for intent, punct in [("statement", "."), ("question", "?")]:
            text = words + punct
            if text in training:
                raise ValueError(f"Training utterance in prosody panel: {text}")
            ids = phone_ids(text, lexicon)
            sound, duration = session.run(
                None,
                {
                    "tokens": np.array([ids], dtype=np.int64),
                    "style": style[len(ids) - 2],
                    "speed": np.array([1.0], dtype=np.float32),
                },
            )
            if sound.size != 600 * int(duration.sum()):
                raise ValueError("Reference timing mismatch")
            pcm = np.rint(np.clip(sound.flatten(), -1, 1) * 32767).astype("<i2")
            path = out / f"{i:02}-{intent}.wav"
            write_wav(path, np.pad(pcm, (0, RATE // 2)))
            rows.append(
                {
                    "pair": i,
                    "intent": intent,
                    "text": text,
                    "phones": ids,
                    "wav": path.name,
                    "sha256": file_hash(path),
                }
            )
    write_json(out / "manifest.json", rows)


def terminal_movement(pcm):
    result = acoustic(pcm)
    if result is None:
        return None
    f0 = result[1]
    voiced = f0[np.isfinite(f0)]
    if len(voiced) < 32:
        return None
    # Median F0 in the final 160 ms of voiced frames relative to the preceding
    # 160 ms. Unvoiced consonants and silence do not supply F0 observations.
    return float(12 * np.log2(np.median(voiced[-16:]) / np.median(voiced[-32:-16])))


def score(refs, out, voice, device):
    import torch

    from src.codec import FRAME

    from .voice import CODEC, Speaker, read_pcm

    out.mkdir(parents=True, exist_ok=False)
    speaker = Speaker(voice, device)
    paired = {}
    words_by_pair = {}
    for row in json.loads((refs / "manifest.json").read_text()):
        words = row["text"][:-1]
        expected_end = {"question": "?", "statement": "."}[row["intent"]]
        if (
            row["text"][-1] != expected_end
            or words_by_pair.setdefault(row["pair"], words) != words
            or row["intent"] in paired.get(row["pair"], {})
        ):
            raise ValueError(
                "Each pitch pair needs the same words and two distinct endings"
            )
        path = refs / row["wav"]
        if (
            file_hash(path) != row["sha256"]
            or speaker.phones(row["text"]) != row["phones"]
        ):
            raise ValueError("Reference waveform or pronunciation differs")
        signal = read_pcm(path)
        framed = np.pad(signal, (0, -len(signal) % FRAME)).reshape(-1, FRAME)
        blocks = []
        with speaker.codec.stream():
            for frame in framed:
                x = torch.from_numpy(frame.astype(np.float32) / 32768.0).to(device)[
                    None, None
                ]
                rec = speaker.codec.model.decode(speaker.codec.model.encode(x))
                blocks.append(
                    rec.flatten()
                    .mul(32768)
                    .round()
                    .clamp(-32768, 32767)
                    .short()
                    .cpu()
                    .numpy()
                )
        own = np.concatenate([x.numpy() for x in speaker.chunks(row["text"])])
        write_wav(out / row["wav"], own)
        measures = {
            k: terminal_movement(s)
            for k, s in [
                ("reference", signal),
                ("codec", np.concatenate(blocks)),
                ("model", own),
            ]
        }
        paired.setdefault(row["pair"], {})[row["intent"]] = measures
    pairs = []
    for i, results in paired.items():
        contrasts = {
            k: (
                results["question"][k] - results["statement"][k]
                if results["question"][k] is not None
                and results["statement"][k] is not None
                else None
            )
            for k in results["question"]
        }
        qualified = (
            contrasts["reference"] is not None
            and contrasts["codec"] is not None
            and min(abs(contrasts["reference"]), abs(contrasts["codec"])) >= 1
            and contrasts["reference"] * contrasts["codec"] > 0
        )
        pairs.append(
            {
                "words": words_by_pair[i],
                "movement_semitones": results,
                "question_minus_statement": contrasts,
                "qualified": qualified,
            }
        )
    subset = [p["question_minus_statement"] for p in pairs if p["qualified"]]
    measured = [p for p in subset if p["model"] is not None]
    summary = {
        "pairs": len(pairs),
        "qualified_controls": len(subset),
        "model_measurable": len(measured),
        "model_matches_direction": sum(p["model"] * p["codec"] > 0 for p in measured),
        "matched_direction_and_at_least_one_semitone": sum(
            p["model"] * p["codec"] > 0 and abs(p["model"]) >= 1 for p in measured
        ),
        "codec_positive": sum(p["codec"] > 0 for p in measured),
        "codec_negative": sum(p["codec"] < 0 for p in measured),
        "median_error_if_no_pitch_contrast_semitones": (
            float(np.median([abs(p["codec"]) for p in measured])) if measured else None
        ),
        "median_contrast_error_semitones": float(
            np.median([abs(p["model"] - p["codec"]) for p in measured])
        )
        if measured
        else None,
    }
    write_json(
        out / "report.json",
        {
            "split": "development",
            "voice_sha256": file_hash(voice),
            "codec_sha256": file_hash(CODEC),
            "reference_manifest": file_hash(refs / "manifest.json"),
            "summary": summary,
            "pairs": pairs,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["render", "score"])
    p.add_argument("references", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--voice", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--panel", choices=("original", "confirmations"), help="Stimulus set to render"
    )
    args = p.parse_args()
    if args.command == "render":
        render(args.references, args.panel or "original")
    else:
        if args.panel is not None:
            p.error("Scoring uses the rendered manifest. --panel applies to render.")
        score(args.references, args.out, args.voice, args.device)
