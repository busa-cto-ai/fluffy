"""Trace an acoustic service question to its READ occurrence and its generated waveform."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME, RATE

from .carrier_errors import value_words
from .corpus import FIELDS, ROOT, WORK, write_json
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .joint_eval import role_cases
from .measure import abstains
from .range_panels import source_rows
from .range_reader import CLOCK, clock_value
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .service_intent_probe import SCRIPTS
from .session import Receptionist
from .telephone_eval import path_for
from .voice_text import reply


def editions():
    for (name, pack, meta), roles in zip(
        role_cases(), ((0, 1), (1, 0), (1,), (0, 1), ()), strict=True
    ):
        yield name, pack, meta["source"], meta["version"], roles
    # A new source revision uses minute values excluded from the training generator.
    body = "Weekday hours for visitors: 08:05 to 15:50.\nTelephone inquiries: 10:50 to 16:05."
    r, pack = next(
        source_rows(
            {"id": "minutes", "site": "office"},
            900,
            "new-minutes",
            body,
            [[0, 0, 1]],
            905,
        )
    )
    yield "new-minutes", pack, r["source"], r["version"], (0, 1)


def load_engine(run, name, device):
    return Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        run / name / "reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )


def evaluate(run, arm, device, asr):
    ablate = arm.endswith("-zero-values")
    name = arm.removesuffix("-zero-values")
    engine = load_engine(run, name, device)
    if ablate:
        engine.reader.head.values.register_forward_hook(
            lambda _m, _args, y: torch.zeros_like(y)
        )
    dest = run / "replay" / arm
    scans = dest / "asr"
    scans.mkdir(parents=True, exist_ok=True)
    rows, cache, totals = [], {}, defaultdict(Counter)
    cases = list(editions())
    for speaker in ("kal",) if ablate else ("kal", "slt"):
        for i, (field, visit, phone) in enumerate(SCRIPTS[:1] if ablate else SCRIPTS):
            for service, question in enumerate((visit, phone)):
                pcm = np.pad(speech(speaker, question), (2 * FRAME, RATE // 2))
                src = dest / f"caller-{speaker}-{i}-{service}.wav"
                write_wav(src, pcm)
                for name, pack, source, version, roles in cases:
                    # Annotations are evaluated downstream of the normal duplex Session.
                    sound, events = replay(engine, pack, pcm, 2)
                    wav = dest / f"{src.stem}-{name}.wav"
                    write_wav(wav, sound)
                    heard = score_signal(sound, asr, cache, scans)
                    matches = [e for e in events if e["kind"] == "grounded"]
                    ev = matches[0] if len(matches) == 1 else {}
                    target = None
                    if service in roles:
                        match = list(
                            CLOCK.finditer(pack.docs[source]["sections"]["entry"])
                        )[roles.index(service) * 2 + field]
                        target = {"span": list(match.span()), "value": match.group()}
                    expected = reply(
                        field, clock_value(target["value"]) if target else None
                    )
                    audible = (
                        value_words(normalize_clock(heard)) == value_words(expected)
                        if target
                        else abstains(heard)
                    )
                    bound = bool(ev) and (ev.get("source"), ev.get("version")) == (
                        source,
                        version,
                    )
                    route = bool(ev) and (ev["site"], ev["day"], ev["field"]) == (
                        "office",
                        "Monday",
                        FIELDS[field],
                    )
                    exact = "evidence" in ev and ev["evidence"] == target
                    correct = (
                        route
                        and bound
                        and exact
                        and ev.get("label") == expected
                        and audible
                    )
                    scores = {
                        "turns": 1,
                        "supported": int(bool(target)),
                        "bound": int(bound),
                        "route": int(route),
                        "exact": int(exact),
                        "audible": int(audible),
                        "joint": int(correct),
                        "supported_joint": int(bool(target) and correct),
                        "unsupported_numeric": int(
                            target is None and bool(value_words(normalize_clock(heard)))
                        ),
                    }
                    for group in ("all", name, ("visits", "phone")[service]):
                        totals[group].update(scores)
                    rows.append(
                        {
                            "edition": name,
                            "speaker": speaker,
                            "question": question,
                            "service": service,
                            "field": field,
                            "input": file_hash(src),
                            "heard": heard,
                            "expected": expected,
                            "target": target,
                            "source": source,
                            "revision": version,
                            "events": events,
                            "wav": wav.name,
                            "waveform": file_hash(wav),
                            "scores": scores,
                        }
                    )
    write_json(dest / "turns.json", rows)
    write_json(
        ROOT / f"results/service-fusion-replay-{arm}.json",
        {
            "weights": engine.checkpoints,
            "arm": arm,
            "real_time_paced": False,
            "caller_recordings": len({r["input"] for r in rows}),
            "scores": totals,
            "traces": file_hash(dest / "turns.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--arms", nargs="+", default=["slots-37", "speech-37", "speech-37-zero-values"]
    )
    args = p.parse_args()
    asr = load_transcriber(WORK.parent / "whisper-small.en", args.device)
    for arm in args.arms:
        evaluate(args.run, arm, args.device, asr)
