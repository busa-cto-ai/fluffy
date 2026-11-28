"""Transcribe clean and codec-reconstructed references for the same pitch assessment phrases."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .corpus import WORK, write_json
from .measure import edits, tokens
from .pitch_review import stimuli
from .voice import CODEC, read_pcm


@torch.inference_mode()
def check(out, calibration, development, device):
    codec = MimiCodec(device, weights=CODEC)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    out.mkdir(parents=True, exist_ok=False)
    panels = {}
    for panel, ctrl in (("calibration", calibration), ("development", development)):
        rows, _, manifest = stimuli(panel, ctrl)
        targets = {}
        if panel == "calibration":
            bank = torch.load(manifest.parent / "codec.pt", weights_only=True)
            if bank["manifest"] != file_hash(manifest):
                raise ValueError("Mismatched calibration codec targets")
            targets = {r["text"]: r["codes"] for r in bank["samples"]}
        trace = []
        for row in rows:
            path = manifest.parent / row["wav"]
            if file_hash(path) != row["sha256"]:
                raise ValueError("Reference waveform differs from its manifest")
            text = row["text"]
            if targets:
                signal = codec.model.decode(
                    targets[text].T.contiguous()[None].to(device)
                ).flatten()
                pcm = (
                    signal.mul(32768).round().clamp(-32768, 32767).short().cpu().numpy()
                )
            else:
                original = read_pcm(path)
                frames = np.pad(original, (0, -len(original) % FRAME)).reshape(
                    -1, FRAME
                )
                with codec.stream():
                    pcm = np.frombuffer(
                        b"".join(codec.encode_decode(x.tobytes())[0] for x in frames),
                        dtype="<i2",
                    )
            recon = out / (panel + "-" + row["wav"])
            write_wav(recon, pcm)
            ref_words = tokens(text)
            item = {"text": text, "words": len(ref_words)}
            for mode, wav in (("clean", path), ("codec", recon)):
                heard = asr(wav)
                item[mode] = {
                    "sha256": file_hash(wav),
                    "transcript": heard,
                    "errors": edits(ref_words, tokens(heard)),
                }
            trace.append(item)
        total = sum(r["words"] for r in trace)
        scores = {}
        for mode in ("clean", "codec"):
            n = sum(r[mode]["errors"] for r in trace)
            scores[mode] = {
                "exact": sum(r[mode]["errors"] == 0 for r in trace),
                "word_errors": n,
                "reference_words": total,
                "wer": n / total,
            }
        store = out / (panel + "-transcripts.json")
        write_json(store, trace)
        panels[panel] = {
            "utterances": len(rows),
            "scores": scores,
            "manifest_sha256": file_hash(manifest),
            "transcripts_sha256": file_hash(store),
        }
    write_json(
        out / "report.json",
        {
            "codec_sha256": file_hash(CODEC),
            "reference": "kokoro-v1.0/af_heart",
            "panels": panels,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "calibration", "development"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    check(a.out, a.calibration, a.development, a.device)
