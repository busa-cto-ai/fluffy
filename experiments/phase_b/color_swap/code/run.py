"""Replay the live color question with matching acoustics and sampling across colors."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from moshi.models.loaders import get_moshi_lm

from experiments.phase_a.mimi_codec.code.codec import (
    FRAME,
    RATE,
    REPO,
    REVISION,
    MimiCodec,
)
from experiments.phase_b.assistant_history.code.run import place
from experiments.phase_b.voice_adaptation.code.fixtures import encode, synthesize
from experiments.phase_b.voice_adaptation.code.run import (
    CONTEXT,
    SEED,
    apply_adapter,
    generate,
    weight,
)
from experiments.runs import new_run_path

ADAPTER = (
    Path(__file__).resolve().parents[2]
    / "assistant_history/results/first-panel/generated.pt"
)
TICKS = 135


def spoken(text):
    pcm = synthesize("rms", text)
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= 128)
    # Keep 30 ms around the phrase, including low-energy onset and decay.
    return pcm[max(0, active[0] - 720) : active[-1] + 721]


def prepare(codec, out):
    prefix = spoken("My chosen color is")
    suffix = spoken("Which color did I choose?")
    words = {word: spoken(word) for word in ("red", "blue")}
    slot_length = max(map(len, words.values()))
    start = len(prefix) + RATE // 20
    end = start + slot_length
    suffix_start = end + RATE // 5
    common = np.zeros(suffix_start + len(suffix), dtype="<i2")
    common[: len(prefix)] = prefix
    common[suffix_start:] = suffix
    inputs = {}
    for word, samples in words.items():
        clip = common.copy()
        clip[start : start + len(samples)] = samples
        with wave.open(str(out / f"input-{word}.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
            wav.writeframes(clip.tobytes())
        inputs[word] = []
        for onset in (0, 40):
            track = place(clip, onset, TICKS)
            case = dict(
                id=f"{word}-{onset}",
                expected=word,
                onset_tick=onset,
                word_start_s=(onset * FRAME + start) / RATE,
                input_pcm_sha256=hashlib.sha256(track.tobytes()).hexdigest(),
            )
            inputs[word].append((case, encode(codec, track)))
    return inputs, [start, end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    codec = MimiCodec(threads=8)
    inputs, slot = prepare(codec, args.out)
    tokenizer = spm.SentencePieceProcessor(
        model_file=weight("tokenizer_spm_32k_3.model")
    )
    model = get_moshi_lm(
        weight("model.safetensors"),
        device="cpu",
        lm_kwargs_overrides={"context": CONTEXT},
    ).requires_grad_(False)
    report = dict(
        checkpoint=f"{REPO}@{REVISION}",
        seed=SEED,
        context_ticks=CONTEXT,
        color_slot_samples=slot,
        sample_rate=RATE,
        input_ticks=TICKS,
        adapter_sha256=hashlib.sha256(ADAPTER.read_bytes()).hexdigest(),
        conditions="CPU BF16 dialogue, FP32 Mimi, default LMGen sampling",
    )
    for arm in ("frozen", "adapted"):
        if arm == "adapted":
            apply_adapter(
                model, torch.load(ADAPTER, map_location="cpu", weights_only=True)
            )
        cases = []
        for word, batch in inputs.items():
            print(arm, word, flush=True)
            replay = generate(
                model, codec, tokenizer, batch, args.out / arm, record_text_ticks=True
            )
            cases.extend(replay["cases"])
        report[arm] = dict(cases=cases)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
