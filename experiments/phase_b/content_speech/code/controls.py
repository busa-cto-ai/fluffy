"""Locate synthesis errors across teacher phrasing, Mimi, and generated codes."""

import argparse
import json
import wave
from pathlib import Path

import torch

from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import Admission
from src.codec import FRAME, RATE, MimiCodec
from src.prepare import encode
from src.synthesis import load

from .prepare import PANEL


def run(data, checkpoint, out, split, device, weights):
    out.mkdir(parents=True, exist_ok=False)
    rows = {
        r["word"]: r
        for r in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())
    }
    admitted = Admission()
    codec, model = MimiCodec(device), load(checkpoint, device)
    prompts = json.loads(PANEL.read_text())[split]
    cases = []
    for i, phrase in enumerate(prompts):
        raw, reconstructed, exact = [], [], True
        for word in phrase.lower().split():
            row = rows[word]
            admitted.source(data, row, {"mono_target"}, {"train"})
            path = data / row["wav"]
            with wave.open(str(path)) as wav:
                pcm = wav.readframes(row["spoken_ticks"] * FRAME)
                raw.append(pcm.ljust(row["spoken_ticks"] * FRAME * 2, b"\0"))
            torch.set_float32_matmul_precision(
                "high"
            )  # Match training target extraction.
            codes, _ = encode(codec, path)
            torch.set_float32_matmul_precision("highest")
            codes = codes[: row["spoken_ticks"]]
            generated = list(model.frames(model.text_embeddings(word)))
            exact &= len(generated) == len(codes) and all(
                a.equal(b.flatten().cpu()) for a, (_, b) in zip(codes, generated)
            )
            with codec.stream():
                for frame in codes:
                    x = codec.model.decode(frame[None, :, None].long().to(device))
                    reconstructed.append(
                        x.flatten()
                        .mul(32768)
                        .round()
                        .clamp(-32768, 32767)
                        .short()
                        .cpu()
                        .numpy()
                        .astype("<i2")
                        .tobytes()
                    )
        case = {"text": phrase, "exact_reference_codes": exact}
        for name, chunks in [("joined", raw), ("codec", reconstructed)]:
            path = out / f"{name}-{i:02}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                wav.writeframes(b"".join(chunks) + bytes(RATE))
        cases.append(case)
    transcribe = load_transcriber(weights, device)
    for i, case in enumerate(cases):
        for name in ("joined", "codec"):
            case[name] = transcribe(out / f"{name}-{i:02}.wav")
    (out / "controls.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=["development", "test"], required=True)
    parser.add_argument("--whisper", type=Path, default=Path("work/whisper-small.en"))
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    run(a.data, a.checkpoint, a.out, a.split, a.device, a.whisper)
