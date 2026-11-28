"""Measure how an inserted comma changes the audible pause between the same words."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME

from .corpus import WORK, write_json
from .teacher import RATE, VOICE, aligned_voice, phone_ids
from .voice import CODEC, Speaker, read_pcm

PREFIXES = (
    "If that time works",
    "If the room is convenient",
    "To confirm the time",
    "For the appointment",
)
SUFFIXES = (
    "please come to the front desk",
    "please repeat the room number",
    "please say which day works",
)


def activity(pcm):
    # Ten-millisecond RMS frames. Trim the endpoint silence before locating an interior gap.
    hop = RATE // 100
    x = np.pad(pcm.astype(float), (0, -len(pcm) % hop)).reshape(-1, hop)
    rms = np.sqrt(np.mean(x**2, axis=1))
    threshold = max(30.0, rms.max() * 10 ** (-30 / 20))
    return rms >= threshold


def gap_ms(pcm, fraction):
    if len(pcm) == 0:
        return None
    active = activity(pcm)
    voiced = np.flatnonzero(active)
    if len(voiced) < 2:
        return None
    first, last = voiced[0], voiced[-1]
    center = first + fraction * (last - first)
    # Evaluate only interior runs whose midpoints lie within 250 ms of the known clause boundary.
    edges = np.flatnonzero(np.diff(np.r_[False, ~active[first : last + 1], False]))
    lengths = [
        end - start
        for start, end in edges.reshape(-1, 2)
        if abs(first + (start + end - 1) / 2 - center) <= 25
    ]
    return 10 * int(max(lengths, default=0))


def render(out):
    out.mkdir(parents=True, exist_ok=False)
    session, model = aligned_voice()
    style = model.get_voice_style(VOICE)
    lexicon = json.loads((WORK / "speech/train-rich/lexicon.json").read_text())
    training = {
        r["text"]
        for s in ("train", "train-rich")
        for r in json.loads((WORK / "speech" / s / "manifest.json").read_text())
    }
    rows = []
    for i, prefix in enumerate(PREFIXES):
        for j, tail in enumerate(SUFFIXES):
            for mark in ("plain", "comma"):
                text = prefix + (", " if mark == "comma" else " ") + tail + "."
                if text in training:
                    raise ValueError(f"Repeated training script: {text}")
                ids = phone_ids(text, lexicon)
                index = len(phone_ids(prefix, lexicon)) - 1
                assert ids[index] == (lexicon[","][0] if mark == "comma" else 16)
                wave, durations = session.run(
                    None,
                    {
                        "tokens": np.array([ids], dtype=np.int64),
                        "style": style[len(ids) - 2],
                        "speed": np.array([1.0], dtype=np.float32),
                    },
                )
                dur = durations.flatten()
                if len(dur) != len(ids) or wave.size != 600 * int(dur.sum()):
                    raise ValueError("Teacher alignment mismatch")
                pcm = np.rint(wave.flatten().clip(-1, 1) * 32767).astype("<i2")
                boundary_sample = 600 * (dur[:index].sum() + dur[index] / 2)
                voiced = np.flatnonzero(activity(pcm))
                fraction = float(
                    (boundary_sample / (RATE // 100) - voiced[0])
                    / (voiced[-1] - voiced[0])
                )
                if not 0 < fraction < 1:
                    raise ValueError("Predicted boundary outside the speech interval")
                path = out / f"{i}-{j}-{mark}.wav"
                write_wav(path, np.pad(pcm, (0, RATE // 2)))
                rows.append(
                    {
                        "pair": f"{i}-{j}",
                        "condition": mark,
                        "text": text,
                        "phones": ids,
                        "durations": dur.tolist(),
                        "fraction": fraction,
                        "wav": path.name,
                        "sha256": file_hash(path),
                    }
                )
    write_json(out / "manifest.json", rows)


@torch.inference_mode()
def score(refs, out, voices, device):
    from src.codec import MimiCodec

    out.mkdir(parents=True, exist_ok=False)
    codec = MimiCodec(device, weights=CODEC)
    speakers = {name: Speaker(path, device, codec=codec) for name, path in voices}
    modes = [m for name in speakers for m in (name, name + "_teacher_timing")]
    if len(set(modes)) != 2 * len(voices) or set(modes) & {"reference", "codec"}:
        raise ValueError("Each candidate needs a unique name")
    pairs = {}
    for row in json.loads((refs / "manifest.json").read_text()):
        path = refs / row["wav"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("Changed pause reference")
        signal = read_pcm(path)
        pcm = np.pad(signal, (0, -len(signal) % FRAME)).reshape(-1, FRAME)
        with codec.stream():
            decoded = b"".join(codec.encode_decode(frame.tobytes())[0] for frame in pcm)
        samples = {"reference": signal, "codec": np.frombuffer(decoded, dtype="<i2")}
        write_wav(out / f"codec-{row['wav']}", samples["codec"])
        for name, speaker in speakers.items():
            if speaker.phones(row["text"]) != row["phones"]:
                raise ValueError("Pronunciation mismatch")
            samples[name] = np.concatenate(
                [chunk.numpy() for chunk in speaker.chunks(row["text"])]
            )
            write_wav(out / f"{name}-{row['wav']}", samples[name])
            phones = torch.tensor([row["phones"]], device=device)
            state, _, _ = speaker.model.timings(
                phones, torch.tensor([phones.size(1)], device=device)
            )
            durations = torch.tensor(
                [row["durations"]], dtype=torch.float32, device=device
            )
            codes = speaker.model.codes_from_timing(state, durations, codec)
            forced = name + "_teacher_timing"
            samples[forced] = np.concatenate(
                [chunk.numpy() for chunk in speaker.decode(codes)]
            )
            write_wav(out / f"{forced}-{row['wav']}", samples[forced])
        pairs.setdefault(row["pair"], {})[row["condition"]] = {
            k: gap_ms(x, row["fraction"]) for k, x in samples.items()
        }
    results = []
    for pair, variants in pairs.items():
        delta = {
            name: (
                a - variants["plain"][name]
                if a is not None and variants["plain"][name] is not None
                else None
            )
            for name, a in variants["comma"].items()
        }
        qualified = all(
            delta[k] is not None and delta[k] >= 50 for k in ("reference", "codec")
        )
        results.append(
            {
                "pair": pair,
                "gaps_ms": variants,
                "comma_minus_plain_ms": delta,
                "qualified_controls": qualified,
            }
        )
    qualified = [r["comma_minus_plain_ms"] for r in results if r["qualified_controls"]]
    summary = {}
    for name in modes:
        measured = [r for r in qualified if r[name] is not None]
        summary[name] = {
            "measurable": len(measured),
            "gap_increase_at_least_50ms": sum(r[name] >= 50 for r in measured),
            "median_absolute_difference_to_codec_ms": median(
                abs(r[name] - r["codec"]) for r in measured
            )
            if measured
            else None,
        }
    result = {
        "split": "development",
        "phrases": len(pairs),
        "qualified_controls": len(qualified),
        "candidates": summary,
        "pairs": results,
        "voice_sha256": {k: file_hash(v) for k, v in voices},
        "codec_sha256": file_hash(CODEC),
        "reference_manifest": file_hash(refs / "manifest.json"),
    }
    write_json(out / "report.json", result)
    print(result["qualified_controls"], summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("render", "score"))
    p.add_argument("refs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--voice", nargs=2, action="append", metavar=("NAME", "FILE"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.command == "render":
        render(args.refs)
    else:
        if not args.voice or args.out is None:
            p.error("score requires --voice and --out")
        score(args.refs, args.out, [(k, Path(v)) for k, v in args.voice], args.device)
