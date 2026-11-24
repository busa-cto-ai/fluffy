"""Score generated one-word replies with local English Whisper and waveform matching."""

import argparse
import hashlib
import json
import subprocess
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.admission import Admission, file_hash
from src.codec import FRAME, RATE

from .crossed_panel import EXPERIMENT
from .evaluate import write

WHISPER_MODEL = "openai/whisper-small.en"
WHISPER_REVISION = "e8727524f962ee844a7319d92be39ac1bd25655a"


def read(path):
    return json.loads(path.read_text())


def normalize(text):
    return " ".join(
        "".join(
            " " if unicodedata.category(ch).startswith("P") else ch
            for ch in text.casefold()
        ).split()
    )


def samples(path, start):
    with wave.open(str(path)) as audio:
        if audio.getparams()[:3] != (1, 2, RATE):
            raise ValueError(f"Expected 24 kHz mono PCM16: {path}")
        audio.setpos(start)
        pcm = np.frombuffer(audio.readframes(10 * FRAME), dtype="<i2").astype(float)
    return np.pad(pcm, (0, 10 * FRAME - len(pcm)))


def load_transcriber(weights, device):
    digest = hashlib.sha256()
    for path in sorted(weights.iterdir()):
        if path.is_file() and path.suffix in {".safetensors", ".json", ".txt"}:
            digest.update(path.name.encode() + b"\0" + bytes.fromhex(file_hash(path)))
    if (
        digest.hexdigest()
        != "f0501f16290bbd42497c996f5dd880d92ae01fa62d668336788cfb7789848ab0"
    ):
        raise ValueError("Unexpected local Whisper model, vocabulary or configuration")
    processor = WhisperProcessor.from_pretrained(weights, local_files_only=True)
    asr = (
        WhisperForConditionalGeneration.from_pretrained(weights, local_files_only=True)
        .eval()
        .to(device)
    )

    @torch.inference_mode()
    def transcribe(path):
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        x = np.frombuffer(pcm, dtype="<f4")
        if not x.any():
            return ""
        inputs = processor(
            x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        ids = asr.generate(
            **inputs.to(device), do_sample=False, num_beams=1, max_new_tokens=32
        )
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    return transcribe


@torch.inference_mode()
def score(args):
    prior = read(EXPERIMENT / "results/laptop-5090-01/report.json")
    crossed = read(args.crossed / "panel.json")
    if args.baseline and crossed["checkpoint_sha256"] != prior["checkpoint_sha256"]:
        raise ValueError(
            "Crossed and baseline predictions must use the same frozen weights"
        )
    transcribe = load_transcriber(args.whisper, args.device)
    references = {}
    calibration = {}
    ref_data = read(EXPERIMENT / "results/pretraining-control-01/report.json")
    for item in ref_data["codec_control"]["transcripts"]:
        if (item["audio"], item["presentation"]) != ("decoded", "listening"):
            continue
        word = item["word"]
        wav = EXPERIMENT / "data/codec-controls" / f"{word}.wav"
        if file_hash(wav) != item["wav_sha256"]:
            raise ValueError(f"Incorrect codec reference for {word}")
        references[word] = samples(wav, RATE // 4)
        calibration[word] = transcribe(wav)

    admission = Admission()
    candidates = (
        [args.manifest]
        if args.manifest
        else (EXPERIMENT / "data").glob("*/manifest.jsonl")
    )
    manifests = [p for p in candidates if file_hash(p) == crossed["manifest_sha256"]]
    if len(manifests) != 1:
        raise ValueError("Cannot identify the reviewed input manifest")
    cross_root = manifests[0].parent
    expected_rows = {
        row["session_id"]: row
        for row in map(json.loads, manifests[0].read_text().splitlines())
        if row["expected"] is not None
    }
    case_ids = [case["session_id"] for case in crossed["cases"]]
    if len(case_ids) != len(expected_rows) or set(case_ids) != expected_rows.keys():
        raise ValueError("Rendered cases differ from the input manifest")
    clips = []
    for split, group in (
        [("train", "familiar"), ("heldout", "both")] if args.baseline else []
    ):
        root = args.baseline / f"step-550-{split}"
        panel = read(root / "panel.json")
        if panel["checkpoint_sha256"] != crossed["checkpoint_sha256"]:
            raise ValueError("Unexpected baseline checkpoint")
        verified = {
            r["session"]: r["listening_sha256"] for r in prior["splits"][split]["cases"]
        }
        for case in panel["cases"]:
            if case["expected"]:
                wav = root / "blind/listening" / (case["clip"] + ".wav")
                clips.append(
                    (
                        group,
                        case["session"],
                        case,
                        wav,
                        verified[case["session"]],
                        EXPERIMENT
                        / "data/paired-v1"
                        / split
                        / (case["session"] + "-user.wav"),
                    )
                )
    for case in crossed["cases"]:
        source = expected_rows[case["session_id"]]
        source_wav = source.get("user_wav", source.get("wav"))
        if case["wav"] != source_wav or any(
            case[key] != source[key] for key in ("expected", "prompt_end_tick")
        ):
            raise ValueError(
                f"Rendered case differs from its source: {case['session_id']}"
            )
        wav = args.crossed / case["clip"] / "listening.wav"
        clips.append(
            (
                case["changed"],
                case["session_id"],
                case,
                wav,
                case["listening_sha256"],
                cross_root / case["wav"],
            )
        )

    rows = []
    for group, name, case, wav, digest, user in clips:
        admission.prompt(user, {"train", "evaluation"})
        user_text = transcribe(user)
        if file_hash(wav) != digest:
            raise ValueError(f"Listening file changed: {wav}")
        text = transcribe(wav)
        sims = {}
        prediction = "silence"
        if case["voiced_ticks"]:
            onset = (
                min(case["voiced_ticks"]) * FRAME - case["listening_sample_interval"][0]
            )
            x = samples(wav, onset)
            for word, y in references.items():
                denom = np.linalg.norm(x) * np.linalg.norm(y)
                sims[word] = float(np.dot(x, y) / denom) if denom else 0.0
            first, second = sorted(sims, key=sims.get, reverse=True)
            prediction = (
                first
                if sims[first] >= 0.98 and sims[first] - sims[second] >= 0.1
                else "unclassified"
            )
        expected = case["expected"]
        rows.append(
            {
                "group": group,
                "session": name,
                "expected": expected,
                "whisper": text,
                "input_whisper": user_text,
                "input_color_exact": set(normalize(user_text).split()).intersection(
                    references
                )
                == {expected},
                "template": prediction,
                "similarity": sims,
                "asr_exact": bool(case["voiced_ticks"]) and normalize(text) == expected,
                "voiced_ticks": case["voiced_ticks"],
                "prompt_end_tick": case["prompt_end_tick"],
                "listening_sha256": digest,
            }
        )
    summary = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        subset = [r for r in rows if r["group"] == group]
        pairs = defaultdict(list)
        for r in subset:
            pairs[r["session"].rsplit("-", 1)[0]].append(r)
        if not pairs or not all(
            {r["expected"] for r in pair} == {"red", "blue"} and len(pair) == 2
            for pair in pairs.values()
        ):
            raise ValueError(f"Incomplete color pairs in {group}")
        summary[group] = {
            "answers": len(subset),
            "pairs": len(pairs),
            "input_color_exact": sum(r["input_color_exact"] for r in subset),
            "asr_exact": sum(r["asr_exact"] for r in subset),
            "asr_pairs": sum(
                all(r["asr_exact"] for r in pair) for pair in pairs.values()
            ),
            "template_exact": sum(r["template"] == r["expected"] for r in subset),
            "template_pairs": sum(
                all(r["template"] == r["expected"] for r in pair)
                for pair in pairs.values()
            ),
        }
    write(
        args.out,
        {
            "checkpoint_sha256": crossed["checkpoint_sha256"],
            "manifest_sha256": crossed["manifest_sha256"],
            "asr_model": WHISPER_MODEL,
            "asr_revision": WHISPER_REVISION,
            "asr_calibration": calibration,
            "template_method": "Compare 800 ms from first voiced tick to the two Mimi-decoded reference words with cosine similarity. Require at least 0.98 and a margin of 0.1; otherwise leave unclassified.",
            "summary": summary,
            "cases": rows,
        },
    )
    print(calibration, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("crossed", "whisper", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--baseline", type=Path, help="Also rescore the original train/held-out replies"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--manifest", type=Path, help="Source manifest for a generated training panel"
    )
    score(parser.parse_args())
