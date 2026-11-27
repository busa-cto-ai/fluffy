"""Run the released MoshiRAG modules with externally supplied, time-aligned evidence."""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .common import ROOT, WORK, dump, jsonl
from .panel import FRAME, load_pcm, panel

ASSETS = Path("work/moshirag-assets")
TAG = "reference_with_time"
BANK_FILE = WORK / "moshirag-reference.pt"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def references():
    from moshi.conditioners import ConditionAttributes
    from moshi.models import loaders

    cfg = json.loads((ASSETS / "config.json").read_text())
    spec = cfg["conditioners"][TAG]
    spec["multi_arc_encoder"]["tokenizer_name"] = str(ASSETS / "llama-tokenizer")
    cfg["conditioners"] = {TAG: spec}
    cfg["fuser"]["prepend"] = []
    provider = loaders.get_conditioner_provider(cfg["dim"], "cuda", cfg).eval()
    fuser = loaders.get_condition_fuser(cfg)
    module = provider.conditioners[TAG]
    # Identical load order to EncoderService. CPU mappings avoid duplicate GPU weights.
    prefix = "condition_provider.conditioners." + TAG + "."
    with safe_open(ASSETS / "model.safetensors", framework="pt") as f:
        tensor_names = f.keys()
        weights = {
            k.removeprefix(prefix): f.get_tensor(k)
            for k in tensor_names
            if k.startswith(prefix)
        }
    weights.update(load_file(ASSETS / "arc.safetensors"))
    missing, extra = module.load_state_dict(weights, strict=False)
    if missing:
        raise ValueError(f"Missing reference parameters: {missing}")
    del weights
    banks, measurements = {}, []
    for text in dict.fromkeys(case["passage"] for case in panel()):
        start = time.perf_counter()
        encoded = provider(
            provider.prepare([ConditionAttributes(text={TAG: text}, tensor={})])
        )
        bank = fuser.get_streaming_sum(encoded).detach().cpu()
        assert (
            bank.ndim == 3
            and bank.size(0) == 1
            and bank.size(1) > 0
            and bank.size(2) == 4096
            and torch.isfinite(bank).all()
        )
        banks[text] = bank[0]
        measurements.append(
            {
                "passage": text,
                "frames": bank.size(1),
                "encoding_ms": (time.perf_counter() - start) * 1000,
            }
        )
    torch.save(banks, BANK_FILE)
    dump(
        ROOT / "results/moshirag-reference.json",
        {"extra_checkpoint_keys": extra, "passages": measurements},
    )


def frontend():
    from huggingface_hub import hf_hub_download
    from moshi.conditioners import ConditionAttributes
    from moshi.models import LMGen, loaders

    cache = {
        "repo_id": "kyutai/moshiko-pytorch-bf16",
        "revision": "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",
        "local_files_only": True,
    }
    release = json.loads((ROOT / "data/external-release.json").read_text())
    assets = release["codec_and_speech_vocabulary"]
    names = (
        "tokenizer-e351c8d8-checkpoint125.safetensors",
        "tokenizer_spm_32k_3.model",
    )
    local = [Path(hf_hub_download(filename=name, **cache)) for name in names]
    for path, name in zip(local, names, strict=True):
        if assets[name] and sha(path) != assets[name]:
            raise ValueError(f"Incompatible cached asset {name}")
    info = loaders.CheckpointInfo.from_hf_repo(
        "kyutai/moshika-rag-pytorch-bf16",
        ASSETS / "model.safetensors",
        local[0],
        local[1],
        config_path=ASSETS / "config.json",
    )
    mimi = info.get_mimi(device="cuda")
    lm = info.get_moshi(
        device="cuda", dtype=torch.bfloat16, fuse_lora=True, skip_conditioners=[TAG]
    )
    prepared = lm.condition_provider.prepare(
        [ConditionAttributes(text={"first_speaker": "SPEAKER_OTHER"}, tensor={})]
    )
    gen = LMGen(
        lm,
        cfg_coef=1.0,
        condition_tensors=lm.condition_provider(prepared),
        force_streaming_sum=True,
        **info.lm_gen_config,
    )
    return mimi, gen


@torch.inference_mode()
def generate(arm):
    grounded = arm == "generate"
    banks = torch.load(BANK_FILE, weights_only=True) if grounded else {}
    mimi, gen = frontend()
    target = WORK / ("moshirag" if grounded else f"moshirag-{arm}")
    target.mkdir(parents=True, exist_ok=True)
    cases = list(panel())
    frozen_cases = list(
        map(json.loads, (ROOT / "data/comparison-panel.jsonl").read_text().splitlines())
    )
    if cases != frozen_cases:
        raise ValueError(
            "The recording, passage or release schedule differs from the frozen panel"
        )
    if arm == "smoke":
        cases = cases[:1]
    rows = []
    with mimi.streaming(1), gen.streaming(1):
        # Exercise encode, generation and decode prior to resetting the pair's RNG.
        # Otherwise the first member can consume randomness during CUDA graph capture.
        silence = torch.zeros(1, 1, FRAME, device="cuda")
        for _ in range(12):
            codes = mimi.encode(silence)
            tokens = gen.step(codes[:, : gen.needed_tokens])
            if tokens is not None:
                mimi.decode(tokens[:, 1:].clamp(min=0))
        torch.cuda.synchronize()
        for i, case in enumerate(cases):
            # Use common sampling randomness within each counterfactual pair.
            mimi.reset_streaming()
            gen.reset_streaming()
            torch.manual_seed(42424242 + i // 2)
            frames = load_pcm(Path(case["wav"]))
            pcm, times, triggers = [], [], []
            prefix_digest = hashlib.sha256()
            for tick in range(case["release"] + case["answer_ticks"]):
                start = time.perf_counter()
                x = frames[tick] if tick < len(frames) else np.zeros(FRAME, dtype="<i2")
                user = torch.tensor(x / 32768.0, dtype=torch.float32, device="cuda")[
                    None, None
                ]
                codes = mimi.encode(user)
                if tick == case["release"] and grounded:
                    gen.update_streaming_sum_tensors([banks[case["passage"]]])
                gen.apply_pending_streaming_sum_condition(
                    torch.ones(1, dtype=torch.bool)
                )
                tokens = gen.step(codes[:, : gen.needed_tokens])
                out = np.zeros(FRAME, dtype="<i2")
                if tokens is not None:
                    if tokens[0, 0, 0].item() == 4:
                        triggers.append(tick)
                    acoustic = tokens[:, 1:]
                    if (acoustic != gen.lm_model.ungenerated_token_id).all():
                        out = (
                            mimi.decode(acoustic)
                            .flatten()
                            .mul(32768)
                            .round()
                            .clamp(-32768, 32767)
                            .short()
                            .cpu()
                            .numpy()
                        )
                if tick >= case["release"]:
                    pcm.append(out)
                else:
                    prefix_digest.update(out.tobytes())
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
            path = target / (case["id"] + ".wav")
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", "PCM"))
                f.writeframes(np.concatenate(pcm).astype("<i2").tobytes())
            rows.append(
                {
                    "id": case["id"],
                    "expected": case["expected"],
                    "wav": str(path),
                    "sha256": sha(path),
                    "over_80ms": sum(t > 80 for t in times),
                    "compute_ms_p99": float(np.percentile(times, 99)),
                    "reference": grounded,
                    "input_sha256": case["sha256"],
                    "pre_release_pcm_sha256": prefix_digest.hexdigest(),
                    "seed": 42424242 + i // 2,
                    "reference_frames": len(banks[case["passage"]]) if grounded else 0,
                    "release": case["release"],
                    "rag_triggers": triggers,
                }
            )
            jsonl(target / "outputs.jsonl", rows)
            print("Rendered", len(rows), "/", len(cases), flush=True)


def score(grounded):
    from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
    from experiments.phase_b.b3_evidence.code.evaluate import transcript_fact

    name = "moshirag" if grounded else "moshirag-no-reference"
    rows = list(
        map(json.loads, (WORK / name / "outputs.jsonl").read_text().splitlines())
    )
    cases = list(panel())
    assert [r["id"] for r in rows] == [c["id"] for c in cases]
    control_path = ROOT / "results/moshirag-no-reference-trials.jsonl"
    controls = {}
    if grounded and control_path.exists():
        controls = {
            row["id"]: row
            for row in map(json.loads, control_path.read_text().splitlines())
        }
    scorer = load_transcriber(Path("work/whisper-small.en"), "cuda")
    transcripts = {}
    for case, row in zip(cases, rows, strict=True):
        path = Path(row["wav"])
        if (
            sha(path) != row["sha256"]
            or case["sha256"] != row["input_sha256"]
            or row["reference"] != grounded
            or row["expected"] != case["expected"]
            or row["release"] != case["release"]
            or grounded != (row["reference_frames"] > 0)
        ):
            raise ValueError(f"Unmatched or damaged output: {row['id']}")
        with wave.open(str(path)) as audio:
            assert audio.getparams()[:4] == (1, 2, 24000, FRAME * case["answer_ticks"])
        if controls:
            control = controls[row["id"]]
            for field in ("seed", "input_sha256", "release", "pre_release_pcm_sha256"):
                if control[field] != row[field]:
                    raise ValueError(
                        f"Grounded and withheld replays disagree before publication: {row['id']}"
                    )
        if row["sha256"] not in transcripts:
            transcripts[row["sha256"]] = scorer(path)
        row["transcript"] = transcripts[row["sha256"]]
        row["spoken"] = transcript_fact(row["transcript"])
    both_correct, same_waveform = 0, 0
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["input_sha256"] == b["input_sha256"] and a["seed"] == b["seed"]
        assert a["expected"] != b["expected"] and a["release"] == b["release"]
        assert a["pre_release_pcm_sha256"] == b["pre_release_pcm_sha256"]
        same_waveform += a["sha256"] == b["sha256"]
        both_correct += a["spoken"] == a["expected"] and b["spoken"] == b["expected"]
    if not grounded and same_waveform != len(rows) // 2:
        raise ValueError(
            "Matched no-reference replays diverged with identical input and seed"
        )
    jsonl(ROOT / f"results/{name}-trials.jsonl", rows)
    dump(
        ROOT / f"results/{name}-score.json",
        {
            "supplied_evidence": grounded,
            "trials": len(rows),
            "recordings": len(rows) // 2,
            "correct_trials": sum(row["expected"] == row["spoken"] for row in rows),
            "both_assignments_correct": both_correct,
            "same_waveform_pairs": same_waveform,
            "prefixes_checked_against_withheld_control": len(controls),
            "native_retrieval_signal_before_deadline": sum(
                bool(row["rag_triggers"]) for row in rows
            ),
            "missed_80ms_compute_deadlines": sum(row["over_80ms"] for row in rows),
            "measured_ticks": sum(
                case["release"] + case["answer_ticks"] for case in cases
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=(
            "references",
            "generate",
            "smoke",
            "score",
            "no-reference",
            "score-no-reference",
        ),
    )
    step = parser.parse_args().step
    if step == "references":
        references()
    elif step in ("score", "score-no-reference"):
        score(grounded=step == "score")
    else:
        generate(step)
