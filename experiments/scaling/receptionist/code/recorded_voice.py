"""Compare the same closing time in continuous speech, a PCM crop, and single-voice controls."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .corpus import ROOT, WORK, write_json
from .governing_clock_words import normalize_clock
from .listener_review import read
from .measure import prosody, tokens
from .reasoning_data import BASE
from .teacher import VOICE, aligned_voice, phone_ids
from .voice import Speaker, read_pcm
from .voice_text import reply


@torch.inference_mode()
def evaluate(run, device):
    import onnxruntime as ort

    dest = run / "voice-controls"
    dest.mkdir(exist_ok=True)
    refdir = WORK / "teacher"
    lex = WORK / "speech-meridiem-v2/lexicon.json"
    lexicon = read(lex)
    ort.set_seed(5179)
    session, kokoro = aligned_voice()
    style = kokoro.get_voice_style(VOICE)
    speaker = Speaker(
        BASE / "voice.pt", device, codec_weights=BASE / "mimi.safetensors"
    )
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    ref = run / "telephone/lexical/office-grace2/0ade4b6adcf941f0.json"
    trials = read(ref)["editions"]
    plans = [
        (t["gold"]["spans"]["opening"]["value"], t["gold"]["spans"]["closing"]["value"])
        for t in trials[:2]
    ]
    # The third pair shares the closing value and changes only its preceding sentence.
    plans.append(("11:30", plans[0][1]))
    result = []
    for i, (first, last) in enumerate(plans):
        text = [reply(0, first), reply(1, last)]
        codes = [speaker.prepare(s) for s in text]

        def decode(c):
            return np.concatenate([block.numpy() for block in speaker.decode(c)])[
                : c.shape[-1] * FRAME
            ]

        full = decode(torch.cat(codes, dim=-1))
        cut = codes[0].shape[-1] * FRAME
        single_last = decode(codes[1])
        reset = np.concatenate([decode(codes[0]), single_last])
        anchor = None
        if i < 2:
            t = trials[i]
            path = ref.parent / t["wav"]
            (ground,) = [e for e in t["events"] if e["kind"] == "grounded"]
            audio = read_pcm(path)
            start = ground["tick"] * FRAME
            if file_hash(path) != t["sha256"] or not np.array_equal(
                audio[start : start + len(full)], full
            ):
                raise ValueError(
                    "Synthesized diagnostic differs from the recorded model output"
                )
            anchor = t["sha256"]
        phrase = " ".join(text)
        ids = phone_ids(phrase, lexicon)
        wave_out, lengths = session.run(
            None,
            {
                "tokens": np.array([ids], dtype=np.int64),
                "style": style[len(ids) - 2],
                "speed": np.array([1.0], dtype=np.float32),
            },
        )
        if wave_out.size != int(lengths.sum()) * 600:
            raise ValueError("Incomplete speech reference")
        teacher = np.rint(np.clip(wave_out.flatten(), -1, 1) * 32767).astype("<i2")
        padded = np.pad(teacher, (0, -len(teacher) % FRAME + 2 * FRAME))
        with speaker.codec.stream():
            reconstructed = np.frombuffer(
                b"".join(
                    speaker.codec.encode_decode(b.tobytes())[0]
                    for b in padded.reshape(-1, FRAME)
                ),
                dtype="<i2",
            )
        conditions = {
            "full": (full, phrase),
            "closing-crop": (full[cut:], text[1]),
            "closing-alone": (single_last, text[1]),
            "reset": (reset, phrase),
            "reset-gap160": (
                np.concatenate((reset[:cut], np.zeros(3840, dtype="<i2"), reset[cut:])),
                phrase,
            ),
            "reference": (teacher, phrase),
            "reference-mimi": (reconstructed, phrase),
        }
        outcomes = {}
        for mode, (pcm, words) in conditions.items():
            f = dest / f"{i}-{mode}.wav"
            write_wav(f, np.pad(pcm, (0, 12000)))
            heard = asr(f)
            outcomes[mode] = {
                "heard": heard,
                "exact_words": tokens(normalize_clock(heard)) == tokens(words),
                "sha256": file_hash(f),
            }
        result.append(
            {
                "words": phrase,
                "source_playout": anchor,
                "codes": [
                    hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest() for c in codes
                ],
                "boundary_sample": cut,
                "prosody": prosody(full, teacher),
                "conditions": outcomes,
            }
        )
    write_json(
        ROOT / "results/recorded-fields-voice.json",
        {
            "voice": file_hash(BASE / "voice.pt"),
            "codec": file_hash(BASE / "mimi.safetensors"),
            "teacher": file_hash(refdir / "aligned.onnx"),
            "style": VOICE,
            "anchors": file_hash(ref),
            "examples": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
