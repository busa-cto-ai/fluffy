"""Compare free-running voices to the same streaming codec controls on each utterance."""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np

from .corpus import write_json
from .measure import edits, tokens
from .voice import read_pcm
from .voice_text import UNKNOWN


@cache
def mel_bank():
    rate, nfft = 24000, 1024
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    points = mel_to_hz(np.linspace(hz_to_mel(70), hz_to_mel(9000), 42))
    frequencies = np.fft.rfftfreq(nfft, 1 / rate)
    bands = np.stack(
        [
            np.maximum(
                0, np.minimum((frequencies - a) / (b - a), (c - frequencies) / (c - b))
            )
            for a, b, c in zip(points[:-2], points[1:-1], points[2:], strict=True)
        ]
    )
    return bands / np.maximum(bands.sum(1, keepdims=True), 1e-8)


def spectrum(path):
    signal = read_pcm(path).astype(np.float64) / 32768
    # Match active levels so a constant playback gain cannot improve this score.
    peak = np.max(np.abs(signal))
    if peak < 0.005:
        raise ValueError(f"Expected audible output in {path}")
    active = np.flatnonzero(np.abs(signal) > max(0.008, 0.02 * peak))
    signal = np.pad(signal[active[0] : active[-1] + 1], (480, 480))
    frames = np.lib.stride_tricks.sliding_window_view(signal, 960)[::480]
    frames = frames * np.hanning(960)
    magnitude = np.abs(np.fft.rfft(frames, n=1024, axis=-1)) ** 2
    power = magnitude @ mel_bank().T
    return np.maximum(
        -60, 10 * np.log10(np.maximum(power, 1e-12) / np.percentile(power, 99))
    )


def aligned_error(x, y):
    # Endpoint-constrained DTW with a 20% band and a penalty for time warping.
    # Compare matching words even when generated phone timing varies slightly.
    local = np.abs(x[:, None, :] - y[None, :, :]).mean(2)
    n, m = local.shape
    cumulative = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), dtype=np.int32)
    cumulative[0, 0] = 0
    radius = max(3, round(0.2 * m))
    for i in range(1, n + 1):
        center = round(i * m / n)
        for j in range(max(1, center - radius), min(m, center + radius) + 1):
            choices = (
                cumulative[i - 1, j - 1],
                cumulative[i - 1, j] + 1,
                cumulative[i, j - 1] + 1,
            )
            option = int(np.argmin(choices))
            pi, pj = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[option]
            cumulative[i, j] = choices[option] + local[i - 1, j - 1]
            steps[i, j] = 1 + steps[pi, pj]
    return float(cumulative[n, m] / steps[n, m])


def report(sources, dest):
    compared = {}
    scripts = None
    codec_cache = {}
    for label, directory in sources:
        directory = Path(directory)
        raw = json.loads((directory / "report.json").read_text())
        if raw["split"] != "development":
            raise ValueError(
                "Compare candidate voices on development before final selection"
            )
        rows = []
        texts = {r["text"] for r in raw["phrases"]}
        if scripts is not None and texts != scripts:
            raise ValueError("Voice panels do not cover the same scripts")
        scripts = texts
        for item in raw["phrases"]:
            conditions = item["conditions"]
            ctrl = conditions["codec"]
            known = codec_cache.get(item["text"])
            if known is None:
                known = (ctrl["sha256"], spectrum(directory / ctrl["wav"]))
                codec_cache[item["text"]] = known
            elif known[0] != ctrl["sha256"]:
                raise ValueError("Codec control waveform changed between panels")
            out = conditions["generated"]
            errors = edits(tokens(item["text"]), tokens(out["transcript"]))
            rows.append(
                {
                    "text": item["text"],
                    "transcript": out["transcript"],
                    "errors": errors,
                    "words": len(tokens(item["text"])),
                    "aligned_mel_db": aligned_error(
                        spectrum(directory / out["wav"]), known[1]
                    ),
                }
            )
        factual = [r for r in rows if r["text"] != UNKNOWN]
        abstention = next(r for r in rows if r["text"] == UNKNOWN)
        compared[label] = {
            "voice_sha256": raw["voice_sha256"],
            "source": directory.name,
            "held_out_phrases": len(factual),
            "exact": sum(r["errors"] == 0 for r in factual),
            "wer": sum(r["errors"] for r in factual) / sum(r["words"] for r in factual),
            "median_aligned_mel_db": float(
                np.median([r["aligned_mel_db"] for r in factual])
            ),
            "abstention_transcript": abstention["transcript"],
            "phrases": rows,
        }
    write_json(
        dest,
        {
            "split": "development",
            "asr": "local Whisper small.en",
            "spectral_measure": "Mean absolute log-mel distance to the same streaming Mimi reconstruction, 40 bands, 20 ms hop, bounded DTW with 1 dB warp penalty. Lower is closer. This is a paired acoustic diagnostic.",
            "runs": compared,
        },
    )
    for label, r in compared.items():
        print(
            label,
            {k: v for k, v in r.items() if k not in ("phrases", "voice_sha256")},
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("LABEL", "DIRECTORY")
    )
    a = p.parse_args()
    report(a.run, a.dest)
