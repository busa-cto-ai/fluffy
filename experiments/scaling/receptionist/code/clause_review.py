"""Compare free-running English clauses with the same text reconstructed by frozen Mimi."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .admission import verify_rows
from .clause_data import FOLDER
from .corpus import WORK, write_json
from .measure import edits, tokens
from .timing_data import TRAIN_ENDS, TRAIN_STARTS
from .voice import CODEC, Speaker, read_pcm
from .voice_report import aligned_error, spectrum


def review(
    out,
    voice,
    device,
    *,
    pause_panel=None,
    rendered=None,
    controls=None,
    train_audit=False,
    short_facts=False,
    development_carriers=False,
    paired_transfer=False,
    depth_transfer=False,
    loss_transfer=False,
    phrase_coverage=False,
    reference_timing=False,
):
    out.mkdir(parents=True, exist_ok=False)
    split = "train-clauses" if train_audit else "calibration-clauses"
    if short_facts:
        split = "calibration-short-facts"
    if development_carriers:
        split = "development-carriers"
    if paired_transfer:
        split = "development-paired-carriers"
    if loss_transfer:
        split = "development-loss-carriers"
    if phrase_coverage:
        split = "development-phrase-coverage"
    if depth_transfer:
        split = "development-depth-carriers"
    refs = WORK / FOLDER / split if pause_panel is None else pause_panel
    manifest = refs / "manifest.json"
    rows = json.loads(manifest.read_text())
    if pause_panel is None:
        verify_rows(split, "target_voice", rows, speech_folder=FOLDER)
    if train_audit:
        # Compare non-numeric two-clause forms on both splits. The calibration
        # set also has 30 distinct word sequences and both punctuation variants.
        generic = {f"{a} {b}." for a in TRAIN_STARTS for b in TRAIN_ENDS}
        admitted = generic & {r["text"] for r in rows}
        draw = set(random.Random(5239).sample(sorted(admitted), 30))
        rows = [r for r in rows if r["text"].replace(",", "") in draw]
        if len(rows) != 60:
            raise ValueError("Incomplete training audit pairs")
    voice_hash, codec_hash, manifest_hash = map(file_hash, (voice, CODEC, manifest))
    cached = None
    if controls:
        table = json.loads((controls / "report.json").read_text())
        if (table["codec_sha256"], table["references_sha256"]) != (
            codec_hash,
            manifest_hash,
        ):
            raise ValueError("Different calibration controls")
        cached = {r["wav"]: r["modes"]["codec"] for r in table["rows"]}
    if rendered:
        previous = json.loads((rendered / "report.json").read_text())
        if (
            previous["voice_sha256"]["candidate"] != voice_hash
            or previous["codec_sha256"] != codec_hash
            or previous["reference_manifest"] != manifest_hash
        ):
            raise ValueError(
                "Development renders do not match the audited weights and controls"
            )
    speaker = None if rendered else Speaker(voice, device)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    results = []
    for row in rows:
        path = refs / row["wav"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("Reference waveform changed")
        name = row["wav"]
        if rendered:
            paths = {
                k: rendered / (k + "-" + name)
                for k in ("codec", "candidate", "candidate_teacher_timing")
            }
        else:
            if row["phones"] != speaker.phones(row["text"]):
                raise ValueError("Reference and candidate pronunciations differ")
            paths = {
                "codec": (controls or out) / ("codec-" + name),
                "candidate": out / ("candidate-" + name),
            }
            if cached is None:
                raw = read_pcm(path)
                frames = np.pad(raw, (0, -len(raw) % FRAME)).reshape(-1, FRAME)
                with speaker.codec.stream():
                    pcm = b"".join(
                        speaker.codec.encode_decode(frame.tobytes())[0]
                        for frame in frames
                    )
                write_wav(paths["codec"], np.frombuffer(pcm, dtype="<i2"))
            write_wav(
                paths["candidate"],
                np.concatenate([x.numpy() for x in speaker.chunks(row["text"])]),
            )
            if reference_timing:
                with torch.inference_mode():
                    phones = torch.tensor([row["phones"]], device=device)
                    state, _, _ = speaker.model.timings(
                        phones, torch.tensor([phones.size(1)], device=device)
                    )
                    durations = torch.tensor([row["durations"]], device=device).float()
                    codes = speaker.model.codes_from_timing(
                        state, durations, speaker.codec
                    )
                    oracle = out / ("candidate_teacher_timing-" + name)
                    write_wav(
                        oracle,
                        np.concatenate([x.numpy() for x in speaker.decode(codes)]),
                    )
                    paths["candidate_teacher_timing"] = oracle
        ref_spec = spectrum(paths["codec"])
        measurements = {}
        for mode, wav in paths.items():
            digest = file_hash(wav)
            if cached is not None and mode == "codec":
                metrics = cached[name]
                if digest != metrics["sha256"]:
                    raise ValueError("Cached control waveform changed")
            else:
                transcript = asr(wav)
                metrics = {
                    "sha256": digest,
                    "transcript": transcript,
                    "word_errors": edits(tokens(row["text"]), tokens(transcript)),
                    "aligned_mel_db": 0.0
                    if mode == "codec"
                    else aligned_error(spectrum(wav), ref_spec),
                }
            measurements[mode] = metrics
        results.append({"text": row["text"], "wav": name, "modes": measurements})
    summary = {
        mode: {
            "exact": sum(r["modes"][mode]["word_errors"] == 0 for r in results),
            "wer": sum(r["modes"][mode]["word_errors"] for r in results)
            / sum(len(tokens(r["text"])) for r in results),
            "median_aligned_mel_db": median(
                r["modes"][mode]["aligned_mel_db"] for r in results
            ),
        }
        for mode in results[0]["modes"]
    }
    write_json(
        out / "report.json",
        {
            "split": "development" if pause_panel else split,
            "utterances": len(rows),
            "references_sha256": manifest_hash,
            "voice_sha256": voice_hash,
            "codec_sha256": codec_hash,
            "scores": summary,
            "rows": results,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--voice", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--pause-panel", type=Path)
    panel.add_argument("--short-facts", action="store_true")
    panel.add_argument("--development-carriers", action="store_true")
    panel.add_argument("--paired-transfer", action="store_true")
    panel.add_argument("--depth-transfer", action="store_true")
    panel.add_argument("--loss-transfer", action="store_true")
    panel.add_argument("--phrase-coverage", action="store_true")
    p.add_argument("--reference-timing", action="store_true")
    panel.add_argument(
        "--train-audit",
        action="store_true",
        help="Use a fixed 30-pair training sample to measure generalization",
    )
    p.add_argument(
        "--rendered",
        type=Path,
        help="Existing pause-panel free and teacher-timed renders",
    )
    p.add_argument(
        "--controls",
        type=Path,
        help="Reuse a previously scored calibration panel's codec audio",
    )
    a = p.parse_args()
    if a.rendered and (not a.pause_panel or a.controls):
        p.error("--rendered requires --pause-panel and provides its own codec controls")
    review(
        a.out,
        a.voice,
        a.device,
        pause_panel=a.pause_panel,
        rendered=a.rendered,
        controls=a.controls,
        train_audit=a.train_audit,
        short_facts=a.short_facts,
        development_carriers=a.development_carriers,
        paired_transfer=a.paired_transfer,
        depth_transfer=a.depth_transfer,
        loss_transfer=a.loss_transfer,
        phrase_coverage=a.phrase_coverage,
        reference_timing=a.reference_timing,
    )
