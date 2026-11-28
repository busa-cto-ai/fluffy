"""Check whether batched training targets survive the deployed streaming decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.codec import FRAME, MimiCodec

from .corpus import WORK, write_json
from .voice import CODEC, read_pcm


@torch.inference_mode()
def run(dest, device):
    dest.mkdir(parents=True, exist_ok=False)
    codec = MimiCodec(device, weights=CODEC)
    root = WORK / "speech/development"
    targets = torch.load(root / "codec.pt", weights_only=True)["samples"]
    refs = {r["text"]: r for r in json.loads((root / "manifest.json").read_text())}
    results = []
    for saved in targets:
        row = refs[saved["text"]]
        reference = read_pcm(root / row["wav"])
        x = np.pad(reference, (0, (-len(reference)) % FRAME))
        codes = []
        with codec.stream():
            for frame in x.reshape(-1, FRAME):
                pcm = torch.from_numpy(frame.astype(np.float32) / 32768).to(device)[
                    None, None
                ]
                codes.append(codec.model.encode(pcm))
        streamed = torch.cat(codes, -1)
        fitted = saved["codes"].T.contiguous().to(device)[None]

        def decode(codes):
            with codec.stream():
                return torch.cat(
                    [
                        codec.model.decode(frame).flatten().cpu()
                        for frame in codes.split(1, -1)
                    ]
                )

        a, b = decode(fitted), decode(streamed)
        n = len(a)
        louder = b[n:].abs() > 0.01
        results.append(
            {
                "text": row["text"],
                "matching_code_fraction": float(
                    (fitted == streamed[:, :, : fitted.size(-1)]).float().mean()
                ),
                "target_frames": fitted.size(-1),
                "stream_frames": streamed.size(-1),
                "missing_tail_above_threshold_ms": float(louder.sum()) / 24,
                "relative_waveform_error": float((a - b[:n]).norm() / b[:n].norm()),
            }
        )
        if row["text"] == "We open at nine ten a.m.":
            for name, pcm in [("target", a), ("stream", b)]:
                write_wav(
                    dest / (name + ".wav"),
                    torch.nn.functional.pad(pcm, (0, 12000))
                    .mul(32768)
                    .round()
                    .clamp(-32768, 32767)
                    .short()
                    .numpy(),
                )
    summary = {
        k: float(np.median([r[k] for r in results]))
        for k in (
            "matching_code_fraction",
            "missing_tail_above_threshold_ms",
            "relative_waveform_error",
        )
    }
    write_json(
        dest / "report.json",
        {"split": "development", "summary": summary, "rows": results},
    )
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.dest, args.device)
