"""Trace the first distinguishing assistant code in the frozen B1 phrasing fit."""

import argparse
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import torch

from src.admission import Admission, file_hash
from src.codec import FRAME, RATE, MimiCodec
from src.context import Pack, Role
from src.prepare import encode
from src.replay import load_policy
from src.shards import Corpus
from src.stream import Stream
from src.trajectory import compile_session, segment

from .crossed_panel import EXPERIMENT
from .evaluate import listening_copy, write
from .score_crossed import WHISPER_MODEL, WHISPER_REVISION, load_transcriber

FIT = EXPERIMENT / "results/phrasing-fit-01"
DETAIL = {"b1v2-kal-today-gap3", "b1v2-rms-today-gap9"}


def ranks(logits, tokens):
    return {
        "top": int(logits.argmax()),
        "ranks": {w: 1 + int((logits > logits[k]).sum()) for w, k in tokens.items()},
        "blue_minus_red_logit": float(logits[tokens["blue"]] - logits[tokens["red"]]),
    }


def first_difference(pair):
    red, blue = (pair[w] for w in ("red", "blue"))
    active = red["active"].bool() & blue["active"].bool()
    t, b = ((red["assistant"] != blue["assistant"]) & active[:, None]).nonzero()[0]
    # Both labels first become distinguishable at the same voice onset.
    assert t == red["active"].nonzero()[0, 0] == blue["active"].nonzero()[0, 0]
    return int(t), int(b), {w: int(s["assistant"][t, b]) for w, s in pair.items()}


def intervention(model, state, codes, book, token):
    # Clamp exactly one decision, then regenerate all later books in depth order.
    codes = codes.clone()
    codes[0, book] = token
    for j in range(book + 1, model.c.books):
        _, logits = model.speech(state, codes)
        codes[0, j] = logits[0, j].argmax()
    return codes


def replay(model, codec, sample, user, fork, mode, clamp, folder, transcribe):
    t0, b0, tokens = fork
    folder.mkdir()
    stream = Stream(
        model, Pack(sample["pack"]), Role(**sample["role"]), clock_events=True
    )
    target = compile_session(sample, model.c)
    device = stream.device
    previous = target["previous"].to(device)
    frames, voiced = [], []
    first_history_diff = None
    result = {}
    try:
        for tick, u in enumerate(user.to(device)):
            if mode == "reference-history":
                stream.previous = previous[tick : tick + 1]
            if first_history_diff is None and not torch.equal(
                stream.previous[0], previous[tick]
            ):
                first_history_diff = tick
            codes, active, _ = stream.step(u, dispatch=False)
            speech = stream.last[5]
            if tick == t0:
                free = stream.last[-1][0, b0]
                result["before_intervention"] = ranks(free, tokens)
                result["active_at_fork"] = active
                if mode == "force-token":
                    assert active
                    codes = intervention(model, speech, codes, b0, tokens[clamp])
                    stream.previous = codes
            if active:
                voiced.append(tick)
            frames.append(codes[0] if active else None)
    finally:
        stream.close()
    wav = folder / "output.wav"
    with codec.stream():
        silence = codec.model.encode(torch.zeros(1, 1, FRAME, device=device))
    with codec.stream(), wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        last = 0
        for codes in frames:
            audio = codec.model.decode(
                silence if codes is None else codes[None, :, None]
            )
            pcm = (audio.flatten().float() * 32768).clamp(-32768, 32767).short().cpu()
            if codes is None:
                pcm.zero_()
                if last:
                    pcm[:120] = torch.linspace(last, 0, 120).short()
            last = int(pcm[-1])
            f.writeframesraw(pcm.numpy().astype("<i2").tobytes())
    clip = folder / "listening.wav"
    listening_copy(wav, clip, voiced)
    return result | {
        "first_previous_frame_different_from_target_tick": first_history_diff,
        "voiced_ticks": voiced,
        "forced_word": clamp,
        "whisper": transcribe(clip),
        "listening_sha256": file_hash(clip),
    }


@torch.inference_mode()
def run(args):
    fit = json.loads((FIT / "fit.json").read_text())
    assert file_hash(args.checkpoint) == fit["checkpoint_sha256"]
    manifest = args.data / "manifest.jsonl"
    assert file_hash(manifest) == fit["train_manifest_additions_sha256"]
    rows = [json.loads(l) for l in manifest.read_text().splitlines()]
    corpus = Corpus([args.codec])
    assert len(rows) == len(corpus)
    admission = Admission()
    corpus.admit(admission, "train", "paired")
    pairs = {}
    for i, (_, entry) in enumerate(corpus.entries):
        row = rows[i]
        admitted = admission.source(args.data, row, {"paired"}, {"train"})
        assert admitted["codec_sha256"] == entry["sha256"]
        key, word = row["session_id"].rsplit("-", 1)
        assert row["expected"] == word
        pairs.setdefault(key, {})[word] = (corpus[i], row)
    args.out.mkdir(parents=True, exist_ok=False)
    model = load_policy(SimpleNamespace(checkpoint=args.checkpoint, device="cuda"))
    codec = MimiCodec("cuda")
    transcribe = load_transcriber(args.whisper, "cuda")
    prior = {
        c["session"]: c
        for c in json.loads((FIT / "training.json").read_text())["cases"]
    }
    cases = []
    for name, contents in pairs.items():
        fork = first_difference({w: data[0] for w, data in contents.items()})
        tick, book, tokens = fork
        for word, (sample, row) in contents.items():
            sid = row["session_id"]
            target = compile_session(sample, model.c)
            assert tick < fit["fit"]["chunk"]
            teacher = {}
            for bf16 in (False, True):
                with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                    (voice, books, _), _, _, _ = segment(
                        model, target, 0, min(len(sample["user"]), fit["fit"]["chunk"])
                    )
                teacher["bf16" if bf16 else "fp32"] = ranks(
                    books[tick, book].float(), tokens
                ) | {"active_at_fork": bool(voice[tick].argmax())}
            case = {
                "session": sid,
                "expected": word,
                "tick": tick,
                "book": book,
                "tokens": tokens,
                "training_history": teacher,
            }
            if name in DETAIL:
                live, _ = encode(codec, args.data / row["user_wav"])
                diff = (live != sample["user"]).nonzero()
                case["input_codes"] = {
                    "count": live.numel(),
                    "different": diff.tolist(),
                }
                arms = {}
                for arm, inp, mode, clamp in (
                    ("prepared-free", sample["user"], "free", None),
                    ("live-free", live, "free", None),
                    ("live-reference-history", live, "reference-history", None),
                    ("live-force-red", live, "force-token", "red"),
                    ("live-force-blue", live, "force-token", "blue"),
                ):
                    arms[arm] = replay(
                        model,
                        codec,
                        sample,
                        inp,
                        fork,
                        mode,
                        clamp,
                        args.out / f"{sid}-{arm}",
                        transcribe,
                    )
                assert (
                    arms["live-free"]["listening_sha256"]
                    == prior[sid]["listening_sha256"]
                )
                case["replays"] = arms
            cases.append(case)
    write(
        args.out / "report.json",
        {
            "checkpoint_sha256": fit["checkpoint_sha256"],
            "manifest_sha256": file_hash(manifest),
            "asr": WHISPER_MODEL,
            "asr_revision": WHISPER_REVISION,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("runs/b1-phrasing-01/fit/last.pt")
    )
    p.add_argument("--data", type=Path, default=Path("work/b1-phrasing/clean-train"))
    p.add_argument("--codec", type=Path, default=Path("work/b1-phrasing/clean-codec"))
    p.add_argument("--whisper", type=Path, default=Path("work/whisper-small.en"))
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
