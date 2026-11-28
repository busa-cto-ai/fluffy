"""Check what service information survives the receptionist's categorical acoustic query."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME, RATE

from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .joint_eval import role_cases
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .session import Receptionist
from .telephone_eval import path_for
from .voice_text import reply

SCRIPTS = (
    (
        0,
        "What time does the office open for visitors on Monday?",
        "What time does the office open for phone calls on Monday?",
    ),
    (
        1,
        "What time does the office close to visitors on Monday?",
        "What time does the office stop taking calls on Monday?",
    ),
    (
        0,
        "On Monday, when can I start visiting the office?",
        "On Monday, when can I start calling the office?",
    ),
    (
        1,
        "On Monday, when does the office stop seeing visitors?",
        "On Monday, when does the office stop answering the phone?",
    ),
)


def probe(run, device):
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        run / "joint-37/reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    dest = run / "query-probe"
    scans = dest / "asr"
    scans.mkdir(exist_ok=True, parents=True)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, rows = {}, []
    counts = Counter()
    cases = role_cases()[:2]
    for speaker in ("kal", "slt"):
        for i, (field, visit, call) in enumerate(SCRIPTS):
            clips = []
            for service, question in enumerate((visit, call)):
                src = dest / f"{speaker}-{i}-{service}.wav"
                pcm = np.pad(speech(speaker, question), (2 * FRAME, RATE // 2))
                write_wav(src, pcm)
                clips.append((src, pcm, asr(src)))
            for edition, (name, pack, gold) in enumerate(cases):
                observed = []
                for service, (src, pcm, asr_input) in enumerate(clips):
                    sound, events = replay(engine, pack, pcm, 2)
                    wave = dest / f"{speaker}-{i}-{service}-{edition}-answer.wav"
                    write_wav(wave, sound)
                    heard = score_signal(sound, asr, cache, scans)
                    t = [e for e in events if e["kind"] == "grounded"]
                    event = t[0] if len(t) == 1 else {}
                    route = [
                        event.get(k)
                        for k in ("site", "day", "field", "source", "version")
                    ]
                    expected = reply(
                        field,
                        (("09:00", "17:00"), ("10:00", "16:00"))[service ^ edition][
                            field
                        ],
                    )
                    right = value_words(normalize_clock(heard)) == value_words(expected)
                    observed.append(
                        {
                            "kind": ("visit", "call")[service],
                            "input": file_hash(src),
                            "input_wav": src.name,
                            "input_heard": asr_input,
                            "query": route,
                            "expected": expected,
                            "plan": event.get("label"),
                            "heard": heard,
                            "correct_time": right,
                            "one_turn": len(t) == 1,
                            "response": file_hash(wave),
                            "wav": wave.name,
                        }
                    )
                a, b = observed
                same = a["one_turn"] and b["one_turn"] and a["query"] == b["query"]
                intended = [
                    "office",
                    "Monday",
                    ("opening", "closing")[field],
                    gold["source"],
                    gold["version"],
                ]
                counts.update(
                    pairs=1,
                    same_query_and_passage=same,
                    matched_intended_route=same and a["query"] == intended,
                    identical_plans_on_same_query=same and a["plan"] == b["plan"],
                    both_times_correct=a["correct_time"] and b["correct_time"],
                    correct_visit=a["correct_time"],
                    correct_phone=b["correct_time"],
                )
                rows.append(
                    {
                        "speaker": speaker,
                        "script": i,
                        "edition": name,
                        "responses": observed,
                    }
                )
    write_json(dest / "pairs.json", rows)
    write_json(
        ROOT / "results/joint-hours-service-query.json",
        {
            "conditions": engine.checkpoints,
            "code": file_hash(Path(__file__)),
            "scripts": SCRIPTS,
            "input_recordings": len(SCRIPTS) * 4,
            "language": "en",
            "query_mode": engine.reader_query,
            "device": device,
            "scores": counts,
            "traces": file_hash(dest / "pairs.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    probe(a.run, a.device)
