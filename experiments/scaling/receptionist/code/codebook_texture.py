"""Isolate phone durations and Mimi's two code groups for the reviewed development line."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME

from .admission import verify_rows
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .teacher import VOICE, aligned_voice
from .voice import Speaker, read_pcm
from .voice_comparison import write_at_matched_level
from .voice_report import aligned_error, spectrum


def reference_durations(phones, pcm):
    session, teacher = aligned_voice()
    wave, duration = session.run(
        None,
        {
            "tokens": np.array([phones], dtype=np.int64),
            "style": teacher.get_voice_style(VOICE)[len(phones) - 2],
            "speed": np.array([1.0], dtype=np.float32),
        },
    )
    clean = np.rint(np.clip(wave.flatten(), -1, 1) * 32767).astype("<i2")
    if len(clean) != 600 * duration.sum() or not np.array_equal(
        np.pad(clean, (0, 12000)), pcm
    ):
        raise ValueError("Teacher timings do not reproduce the reviewed reference")
    return duration.flatten()


def reference_stream(speaker, pcm):
    frames = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
    with speaker.codec.stream():
        encoded = [speaker.codec.encode_decode(frame.tobytes()) for frame in frames]
    codes = torch.cat([code for _, code in encoded], -1)[None]
    return codes, b"".join(samples for samples, _ in encoded)


def aligned_conditions(speaker, phones, durations, reference, device):
    ids = torch.tensor([phones], device=device)
    state, _, _ = speaker.model.timings(ids, torch.tensor([len(phones)], device=device))
    aligned = speaker.model.codes_from_timing(
        state, torch.tensor(durations, device=device)[None], speaker.codec
    )
    reference = reference[:, :, : aligned.size(-1)].to(device)
    if (
        reference.shape != aligned.shape
        or aligned.shape[1] != 8
        or speaker.codec.model.quantizer.n_q_semantic != 1
    ):
        raise ValueError(
            "Expected aligned streams with one first and seven acoustic codebooks"
        )
    return {
        "reference-timing": aligned,
        "reference-first": torch.cat((reference[:, :1], aligned[:, 1:]), dim=1),
        "reference-seven": torch.cat((aligned[:, :1], reference[:, 1:]), dim=1),
        "all-reference": reference,
    }


@torch.inference_mode()
def run(out, bundle, device):
    review = json.loads((ROOT / "results/voice-review-04.json").read_text())
    controls = review["texture_controls"]["files"]
    text = review["texture_controls"]["text"]
    sources = {k: Path(v["source"]) for k, v in controls.items()}
    for k, path in sources.items():
        if file_hash(path) != controls[k]["source_sha256"]:
            raise ValueError(f"Changed {k} waveform")
    voice, mimi = bundle / "voice.pt", bundle / "mimi.safetensors"
    if (file_hash(voice), file_hash(mimi)) != (
        review["baseline_voice_sha256"],
        review["codec_sha256"],
    ):
        raise ValueError("Expected the reviewed candidate 05 and codec")
    teacher_pcm = read_pcm(sources["reference"])
    speaker = Speaker(voice, device, codec_weights=mimi)
    phones = speaker.phones(text)
    manifest = json.loads((sources["reference"].parent / "manifest.json").read_text())
    row = next(r for r in manifest if r["text"] == text)
    if (row["phones"], row["sha256"]) != (
        phones,
        controls["reference"]["source_sha256"],
    ):
        raise ValueError("Reference and renderer need identical input phones")
    durations = reference_durations(phones, teacher_pcm)
    free = speaker.prepare(text)
    reference, decoded = reference_stream(speaker, teacher_pcm)
    if decoded != read_pcm(sources["mimi"]).tobytes():
        raise ValueError("Reference codes must reproduce the reviewed Mimi audio")
    conditions = {
        "free-timing": free,
        **aligned_conditions(speaker, phones, durations, reference, device),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp)
        staged = temp / "audio"
        staged.mkdir()
        results = {}
        for name, codes in conditions.items():
            path = staged / (name + ".wav")
            pcm = torch.cat(list(speaker.decode(codes))).numpy()
            if name == "free-timing" and not np.array_equal(
                pcm, read_pcm(sources["fluffy"])
            ):
                raise ValueError("Free-running control differs from reviewed Fluffy")
            if name == "all-reference":
                n = codes.size(-1) * FRAME
                if not np.array_equal(pcm[:n], read_pcm(sources["mimi"])[:n]):
                    raise ValueError("All-reference control differs from reviewed Mimi")
            raw = temp / "raw.wav"
            write_wav(raw, pcm)
            gain = write_at_matched_level(raw, path)
            results[name] = {
                "wav": path.name,
                "sha256": file_hash(path),
                "gain": gain,
                "frames": codes.size(-1),
            }
        target = spectrum(staged / "all-reference.wav")
        for info in results.values():
            info["aligned_mel_error_db"] = aligned_error(
                spectrum(staged / info["wav"]), target
            )
        write_json(
            staged / "report.json",
            {
                "text": text,
                "split": "development",
                "device": device,
                "voice_sha256": review["baseline_voice_sha256"],
                "codec_sha256": review["codec_sha256"],
                "source_sha256": {k: v["source_sha256"] for k, v in controls.items()},
                "teacher_phone_durations_25ms": durations.tolist(),
                "conditions": results,
                "scope": "One reviewed statement. The four aligned conditions use the original phone durations. Reference-first replaces codebook 0. Reference-seven replaces codebooks 1–7. All use the same streaming decoder and level-matching method. DTW log-mel error measures spectral proximity to the aligned codec control. It is not a perceptual roughness score.",
            },
        )
        staged.rename(out)


@torch.inference_mode()
def run_facts(out, bundle, device, *, acoustic_groups=False):
    root = WORK / FOLDER / "development"
    manifest = root / "manifest.json"
    rows = json.loads(manifest.read_text())
    verify_rows("development", "target_voice", rows, speech_folder=FOLDER)
    prior = json.loads((ROOT / "results/codebook-texture-development.json").read_text())
    voice, mimi = bundle / "voice.pt", bundle / "mimi.safetensors"
    if (file_hash(voice), file_hash(mimi)) != (
        prior["voice_sha256"],
        prior["codec_sha256"],
    ):
        raise ValueError("Factual replication requires the reviewed renderer and codec")
    speaker = Speaker(voice, device, codec_weights=mimi)
    out.parent.mkdir(parents=True, exist_ok=True)
    trace = []
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        for row in rows:
            pcm = read_pcm(root / row["wav"])
            if (
                speaker.phones(row["text"]) != row["phones"]
                or len(pcm) != 600 * sum(row["durations"]) + 12000
            ):
                raise ValueError("Reference phone or duration mismatch")
            reference, decoded = reference_stream(speaker, pcm)
            conditions = aligned_conditions(
                speaker, row["phones"], row["durations"], reference, device
            )
            if acoustic_groups:
                predicted = conditions["reference-timing"]
                correct = conditions["reference-seven"]
                # Both streams have identical timing and Fluffy's predicted codebook 0.
                conditions["reference-1-2"] = torch.cat(
                    (correct[:, :3], predicted[:, 3:]), dim=1
                )
                conditions["reference-3-7"] = torch.cat(
                    (predicted[:, :3], correct[:, 3:]), dim=1
                )
            spectra = {}
            for name, codes in conditions.items():
                samples = torch.cat(list(speaker.decode(codes))).numpy()
                n = codes.size(-1) * FRAME
                if (
                    name == "all-reference"
                    and samples[:n].tobytes() != decoded[: 2 * n]
                ):
                    raise ValueError("Reference decode mismatch")
                raw = folder / "raw.wav"
                write_wav(raw, samples)
                levelled = folder / "levelled.wav"
                write_at_matched_level(raw, levelled)
                spectra[name] = spectrum(levelled)
            errors = {
                k: aligned_error(v, spectra["all-reference"])
                for k, v in spectra.items()
                if k != "all-reference"
            }
            trace.append(
                {
                    "text": row["text"],
                    "source_sha256": row["sha256"],
                    "aligned_mel_error_db": errors,
                }
            )
        result = folder / "results"
        extra = {}
        if acoustic_groups:
            extra = {
                "reference_1_2_closer_than_reference_3_7": sum(
                    r["aligned_mel_error_db"]["reference-1-2"]
                    < r["aligned_mel_error_db"]["reference-3-7"]
                    for r in trace
                ),
                "group_controls": "The mixed arms share candidate 05's codebook 0 and reference phone durations. Each swaps a fixed subset of reference IDs into the predicted sequence. The remaining IDs are held fixed, including later residuals originally selected with a different prefix. This post-hoc oracle measures spectral change under substitution.",
            }
        write_json(
            result / "report.json",
            {
                "split": "development",
                "manifest_sha256": file_hash(manifest),
                "voice_sha256": prior["voice_sha256"],
                "codec_sha256": prior["codec_sha256"],
                "utterances": len(trace),
                "median_aligned_mel_error_db": {
                    k: median(r["aligned_mel_error_db"][k] for r in trace)
                    for k in trace[0]["aligned_mel_error_db"]
                },
                "reference_seven_closer_than_reference_first": sum(
                    r["aligned_mel_error_db"]["reference-seven"]
                    < r["aligned_mel_error_db"]["reference-first"]
                    for r in trace
                ),
                "scope": "All admitted single-voice development time and room replies. All arms use teacher durations. The outcome is spectral distance to each utterance's all-reference Mimi reconstruction. No listener rated these 51 comparisons.",
                **extra,
                "rows": trace,
            },
        )
        result.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--bundle", type=Path, default=Path("models/weights/receptionist-candidate-05")
    )
    parser.add_argument("--device", default="cuda")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument(
        "--facts",
        action="store_true",
        help="Score the aligned swaps on all development factual replies",
    )
    panel.add_argument(
        "--acoustic-groups",
        action="store_true",
        help="Also compare reference acoustic codebooks 1–2 and 3–7 on the factual panel",
    )
    args = parser.parse_args()
    if args.facts or args.acoustic_groups:
        run_facts(
            args.out, args.bundle, args.device, acoustic_groups=args.acoustic_groups
        )
    else:
        run(args.out, args.bundle, args.device)
