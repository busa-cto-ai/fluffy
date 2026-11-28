"""Compare supported five-minute times and new minute values in matched spoken schedules."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .clause_data import FOLDER, render
from .corpus import ROOT, WORK, inventory, write_json
from .listener_review import read
from .reasoning_data import BASE
from .schedule_voice_data import script
from .schedule_voice_eval import decode, reconstruct, score_words
from .voice import Speaker, read_pcm
from .voice_text import reply

SPLIT = "development-schedule-minutes"


def cases():
    clocks = inventory("development", "closing")
    small = [1, 2, 3, 4, 6, 7, 8, 9]
    teens = [11, 12, 13, 14, 16, 17, 18, 19]
    # Use only established English clock pronunciations. Each triplet uses the
    # same opening and closing hour as its five-minute development control.
    rows = []
    for i, control in enumerate(clocks[1:]):
        opening = clocks[i // 2]
        hour = control[:3]
        odd = [21, 23, 26, 29, 31, 34, 38, 41, 43, 47, 52, 59][i]
        for group, value in (
            ("grid", control),
            ("low", hour + f"{small[i % 8]:02d}"),
            ("teens", hour + str(teens[i % 8])),
            ("compound", hour + str(odd)),
        ):
            if value <= opening:
                raise ValueError("Nonchronological time pair")
            rows.append((group, opening, value))
    if len({script((a, b)) for _, a, b in rows}) != len(rows):
        raise ValueError("Repeated adapted clock example")
    return rows


def prepare():
    import onnxruntime as ort

    ort.set_seed(7061)
    render(1, inventories={SPLIT: [script((a, b)) for _, a, b in cases()]})


def evaluate(run, arm, device):
    import torch

    root = WORK / FOLDER / SPLIT
    rows = read(root / "manifest.json")
    verify_rows(SPLIT, "target_voice", rows, speech_folder=FOLDER)
    weight = (
        BASE / "voice.pt" if arm in ("parent", "controls") else run / arm / "voice.pt"
    )
    speak = Speaker(weight, device, codec_weights=BASE / "mimi.safetensors")
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    dest = run / "minutes" / arm
    dest.mkdir(parents=True, exist_ok=True)
    prov = {
        "voice": file_hash(weight),
        "manifest": file_hash(root / "manifest.json"),
        "codec": file_hash(BASE / "mimi.safetensors"),
        "code": file_hash(Path(__file__)),
    }
    marker = dest / "conditions.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Minute panel conditions changed")
    write_json(marker, prov)
    counts = {}
    details = []
    for i, ((group, opening, closing), row) in enumerate(
        zip(cases(), rows, strict=True)
    ):
        text = script((opening, closing))
        if row["text"] != text or speak.phones(text) != row["phones"]:
            raise ValueError("Unmatched minute phrase")
        # Score each checkpoint in its corresponding rendering mode. The main
        # 48-pair factorial comparison evaluates both modes for each checkpoint.
        modes = (
            ("clean", "mimi")
            if arm == "controls"
            else (("whole",) if arm == "together" else ("clauses",))
        )
        for mode in modes:
            out = dest / f"{i:02d}-{mode}.wav"
            saved = out.with_suffix(".json")
            if not saved.exists():
                ref = read_pcm(root / row["wav"])
                if mode == "mimi":
                    pcm = reconstruct(speak.codec, ref)
                elif mode == "clean":
                    pcm = ref
                elif mode == "whole":
                    pcm = decode(speak, speak.prepare(text))
                else:
                    codes = [
                        speak.prepare(reply(j, v))
                        for j, v in enumerate((opening, closing))
                    ]
                    pcm = decode(speak, torch.cat(codes, dim=-1))
                write_wav(out, pcm)
                heard = asr(out)
                record = {
                    "mode": mode,
                    "group": group,
                    "text": text,
                    "heard": heard,
                    "output": file_hash(out),
                    **score_words(heard, text),
                }
                stage = saved.with_suffix(".partial")
                write_json(stage, record)
                stage.replace(saved)
            r = read(saved)
            if r["text"] != text or r["output"] != file_hash(out):
                raise ValueError("Changed minute audio")
            counts.setdefault(mode, {}).setdefault(group, Counter()).update(
                recordings=1, values=r["values"], exact=r["exact"]
            )
            details.append(r)
    write_json(
        ROOT / f"results/schedule-voice-minutes-{arm}.json",
        {"provenance": prov, "counts": counts, "rows": details},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "part", choices=("prepare", "controls", "parent", "separate", "together")
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / ("minutes-" + a.part + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.part == "prepare":
            prepare()
        else:
            evaluate(a.run, a.part, a.device)
