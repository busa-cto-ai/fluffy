"""Blind waveforms and ASR/intonation controls for the owned single-voice renderer."""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .admission import SPEECH_FOLDERS
from .corpus import WORK, write_json
from .measure import edits, prosody, tokens
from .voice import CODEC, Speaker, read_pcm
from .voice_text import UNKNOWN


@torch.inference_mode()
def run(args):
    if args.per_field < 1:
        raise ValueError("--per-field must be positive")
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    # Snapshot once so a concurrent development fit cannot change the evaluated model.
    source = dest / "candidate.pt"
    shutil.copyfile(args.voice, source)
    speaker = Speaker(source, args.device)
    speech_root = WORK / args.speech_folder
    root = speech_root / args.split
    rows = json.loads((root / "manifest.json").read_text())
    rng = random.Random(311)
    selected = []
    field_starts = []
    for prefix in ("We open", "We close", "Please use"):
        pool = [r for r in rows if r["text"].startswith(prefix)]
        field_starts.append(len(selected))
        count = len(pool) if args.all else min(args.per_field, len(pool))
        selected.extend(rng.sample(pool, count))
    ref_unknown = next(
        r
        for r in json.loads((speech_root / "train/manifest.json").read_text())
        if r["text"] == UNKNOWN
    )
    selected.append(
        dict(ref_unknown, wav=str(speech_root / "train" / ref_unknown["wav"]))
    )
    controls = {}
    if args.controls_from:
        previous = json.loads((args.controls_from / "report.json").read_text())
        if (
            previous["split"] != args.split
            or previous.get("reference_manifest") != file_hash(root / "manifest.json")
            or previous.get("codec_sha256") != file_hash(CODEC)
        ):
            raise ValueError("Control inventory or codec mismatch")
        controls = {item["text"]: item["conditions"] for item in previous["phrases"]}
    asr = load_transcriber(Path("work/whisper-small.en"), args.device)
    scored = []
    for i, row in enumerate(selected):
        text = row["text"]
        reference = read_pcm(root / row["wav"])
        output = np.concatenate([b.numpy() for b in speaker.chunks(text)])
        trials = {}
        sounds = {"generated": output}
        if controls:
            for mode in ("reference", "codec"):
                existing = controls[text][mode]
                path = args.controls_from / existing["wav"]
                if file_hash(path) != existing["sha256"]:
                    raise ValueError("Listening control waveform hash changed")
                dst = dest / f"{i:02}-{mode}.wav"
                shutil.copyfile(path, dst)
                trials[mode] = {**existing, "wav": dst.name}
        else:
            x = np.pad(reference, (0, (-len(reference)) % FRAME))
            model = speaker.codec.model
            blocks = []
            with speaker.codec.stream():
                for frame in x.reshape(-1, FRAME):
                    pcm = torch.tensor(
                        frame / 32768.0, dtype=torch.float32, device=args.device
                    )[None, None]
                    decoded = model.decode(model.encode(pcm))
                    blocks.append(
                        decoded.flatten()
                        .mul(32768)
                        .round()
                        .clamp(-32768, 32767)
                        .short()
                        .cpu()
                        .numpy()
                    )
            sounds.update(reference=reference, codec=np.concatenate(blocks))
        for mode, sound in sounds.items():
            wav = dest / f"{i:02}-{mode}.wav"
            write_wav(wav, sound)
            heard = asr(wav)
            target = tokens(text)
            errors = edits(target, tokens(heard))
            trials[mode] = {
                "wav": wav.name,
                "sha256": file_hash(wav),
                "transcript": heard,
                "errors": errors,
                "words": len(target),
                "prosody": prosody(sound, reference),
            }
        scored.append({"text": text, "conditions": trials})
        if args.verbose:
            print(i, text, trials["generated"]["transcript"], flush=True)
    summary = {}
    for mode in ("generated", "reference", "codec"):
        counts = [r["conditions"][mode] for r in scored]
        summary[mode] = {
            "exact": sum(c["errors"] == 0 for c in counts),
            "total": len(counts),
            "wer": sum(c["errors"] for c in counts) / sum(c["words"] for c in counts),
        }
        for metric in (
            "duration_ratio",
            "f0_contour_correlation",
            "median_f0_error_semitones",
            "f0_range_ratio",
        ):
            values = [c["prosody"][metric] for c in counts if metric in c["prosody"]]
            if values:
                summary[mode][metric] = float(np.median(values))
    blind = dest / "blind"
    blind.mkdir()
    key = []
    for i in field_starts:
        modes = ["generated", "reference", "codec"]
        rng.shuffle(modes)
        for letter, mode in zip("ABC", modes, strict=True):
            name = f"{len(key) // 3 + 1}{letter}.wav"
            shutil.copyfile(dest / scored[i]["conditions"][mode]["wav"], blind / name)
            key.append({"clip": name, "condition": mode, "text": scored[i]["text"]})
    write_json(dest / "listening-key.json", key)
    write_json(
        dest / "report.json",
        {
            "voice_sha256": file_hash(source),
            "split": args.split,
            "reference_manifest": file_hash(root / "manifest.json"),
            "codec_sha256": file_hash(CODEC),
            "training_control": UNKNOWN,
            "scores": summary,
            "phrases": scored,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--voice", type=Path, required=True)
    p.add_argument("--split", choices=("development", "test"), default="development")
    p.add_argument("--per-field", type=int, default=4)
    p.add_argument(
        "--all",
        action="store_true",
        help="Score every distinct voice target in this split plus the training abstention.",
    )
    p.add_argument(
        "--controls-from",
        type=Path,
        help="Use the identical scored reference and codec recordings from a prior run.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--verbose", action="store_true", help="Print each decoded transcript."
    )
    p.add_argument("--speech-folder", choices=SPEECH_FOLDERS, default="speech")
    run(p.parse_args())
