"""Replay missed factual utterances with aligned reference timing and codec substitutions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .admission import verify_rows
from .clause_data import FOLDER
from .codebook_texture import aligned_conditions, reference_stream
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .measure import tokens
from .short_fact_voice import NUMERIC_WORDS
from .voice import CODEC, Speaker, read_pcm


def value_words(text):
    return [w for w in tokens(text) if w in NUMERIC_WORDS]


@torch.inference_mode()
def audit(run, device):
    selected = read(run / "selection.json")
    step = selected["selected_step"]
    weight = run / "training" / f"voice-step-{step:06d}.pt"
    if file_hash(weight) != selected["voice_sha256"]:
        raise ValueError("The selected voice checkpoint changed")
    speaker = Speaker(weight, device)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    rows = []
    with TemporaryDirectory(dir=run) as tmp:
        staged = Path(tmp) / "error-audio"
        staged.mkdir()
        for split, folder in (
            ("development", f"dev-{step:06d}"),
            ("development-carriers", "fresh-carrier-fit"),
        ):
            evaluation = read(run / folder / "report.json")
            if (evaluation["voice_sha256"], evaluation["codec_sha256"]) != (
                file_hash(weight),
                file_hash(CODEC),
            ):
                raise ValueError("Free audio belongs to different weights")
            if split == "development":
                misses = {
                    r["text"]: r["conditions"]["generated"]
                    for r in evaluation["phrases"]
                    if r["conditions"]["generated"]["errors"]
                }
            else:
                misses = {
                    r["text"]: r["modes"]["candidate"]
                    for r in evaluation["rows"]
                    if value_words(r["text"])
                    != value_words(r["modes"]["candidate"]["transcript"])
                }
            root = WORK / FOLDER / split
            manifest = read(root / "manifest.json")
            verify_rows(split, "target_voice", manifest, speech_folder=FOLDER)
            for r in manifest:
                text = r["text"]
                if text not in misses:
                    continue
                if speaker.phones(text) != r["phones"]:
                    raise ValueError("Phone sequences differ")
                ref, streamed = reference_stream(speaker, read_pcm(root / r["wav"]))
                streams = {
                    "free": speaker.prepare(text),
                    **aligned_conditions(
                        speaker, r["phones"], r["durations"], ref, device
                    ),
                }
                outcomes = {}
                for mode, codes in streams.items():
                    path = staged / f"{split}-{r['wav'][:-4]}-{mode}.wav"
                    pcm = torch.cat(list(speaker.decode(codes))).numpy()
                    n = FRAME * codes.size(-1)
                    if (
                        mode == "all-reference"
                        and pcm[:n].tobytes() != streamed[: 2 * n]
                    ):
                        raise ValueError(
                            "Decoded reference differs from its streaming control"
                        )
                    write_wav(path, pcm)
                    digest = file_hash(path)
                    if mode == "free" and digest != misses[text]["sha256"]:
                        raise ValueError(
                            "Free-running control differs from evaluated voice"
                        )
                    heard = misses[text]["transcript"] if mode == "free" else asr(path)
                    outcomes[mode] = {
                        "wav": path.name,
                        "sha256": digest,
                        "transcript": heard,
                        "exact": tokens(heard) == tokens(text),
                        "numeric_exact": value_words(heard) == value_words(text),
                    }
                rows.append(
                    {
                        "split": split,
                        "text": text,
                        "reference_sha256": r["sha256"],
                        "modes": outcomes,
                    }
                )
        dest = run / "error-audio"
        if dest.exists():
            if any(
                file_hash(dest / m["wav"]) != m["sha256"]
                for r in rows
                for m in r["modes"].values()
            ):
                raise ValueError("Existing diagnostic audio differs")
        else:
            staged.rename(dest)
    write_json(
        ROOT / "results/carrier-voice-error-audit.json",
        {
            "scope": "Post-selection development diagnosis. Includes every canonical sentence with a word error and every fresh sentence with a normalized numeric mismatch. Reference-timed arms exchange codebook zero, codebooks one to seven or all eight. Scores use Whisper on audio, and cannot establish listener preference.",
            "voice_sha256": file_hash(weight),
            "codec_sha256": file_hash(CODEC),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    audit(args.run, args.device)
