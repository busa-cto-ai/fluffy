"""Intervene only on sentence authority after a real READ, then transcribe actual generated PCM."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .clock_roles_calls import CALLER, schedule, summarize
from .clock_roles_data import DESIGN, editions
from .corpus import ROOT, WORK, write_json
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, inputs, outcome
from .schedule_voice_calls import roster
from .session import Receptionist
from .telephone_binding_audit import clamp
from .telephone_eval import path_for
from .voice import read_pcm


def checked_encode(native, expected, text, *args, **kwargs):
    if text != expected:
        raise ValueError("Oracle must match the actual retrieved body")
    return native(text, *args, **kwargs)


def evaluate(run, device):
    source = ROOT / "results/clock-roles-calls-broad-cross.json"
    prior = read(source)
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        run / "broad-cross/reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    if engine.checkpoints != prior["provenance"]["weights"]:
        raise ValueError("Different system weights")
    engine.slots = partial(controlled_slots, engine.slots, "learned-scoped")
    callers = [(r, p) for r, p in inputs("synthetic") if r["site"] == 0]
    callers.append(next((r, p) for r, p in roster() if r["id"] == CALLER))
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, summaries, records = {}, [], {}
    folder = run / "calls" / "supply-status"
    scans = folder / "asr"
    scans.mkdir(parents=True, exist_ok=True)
    cfg = read(DESIGN)
    for i in range(cfg["speech_books"]):
        key = cfg["speech_start"] + 2 * i
        expected = run / "calls/broad-cross" / str(key) / "turns.json"
        if file_hash(expected) != prior["books"][str(key)]:
            raise ValueError("Learned spoken baseline changed")
        base = read(expected)
        labels = list(editions("development", key, "fresh")) + [None]
        dest = folder / str(key)
        dest.mkdir(exist_ok=True)
        trials = []
        for j, ((edit, pack, gold), row) in enumerate(
            zip(schedule(key), labels, strict=True)
        ):
            text = row["body"] if row else None
            if row and pack.docs[gold["source"]]["sections"]["entry"] != text:
                raise ValueError("Wrong intervention source")
            for k, (r, path) in enumerate(callers):
                ref = base[3 * j + k]
                if (ref["input"], ref["edit"], ref["requested"], ref["gold"]) != (
                    file_hash(path),
                    edit,
                    r["field"],
                    gold["spans"],
                ):
                    raise ValueError("Different caller or book")
                with ExitStack() as hooks:
                    observed = hooks.enter_context(
                        patch.object(
                            engine.text,
                            "encode",
                            side_effect=partial(
                                checked_encode, engine.text.encode, text
                            ),
                        )
                    )
                    if row:
                        valid = [1 if row["active"][f] else 2 for f in row["order"]]
                        hooks.enter_context(
                            engine.reader.binding.status.register_forward_hook(
                                clamp(valid)
                            )
                        )
                    sound, events = replay(engine, pack, read_pcm(path), 2)
                    if observed.call_count != int(row is not None):
                        raise ValueError("Unexpected number of READ encodings")
                wav = dest / (edit + "-" + r["field"] + ".wav")
                write_wav(wav, sound)
                heard = score_signal(sound, asr, cache, scans)
                turns = [e for e in events if e["kind"] == "grounded"]
                keys = ("site", "day", "field", "source", "version", "query", "address")
                if len(turns) != 1 or any(
                    (h in turns[0], turns[0].get(h))
                    != (h in ref["grounded"][0], ref["grounded"][0].get(h))
                    for h in keys
                ):
                    raise ValueError("A pre-reader decision changed")
                trials.append(
                    {
                        "book": str(key),
                        "edit": edit,
                        "requested": r["field"],
                        "input": ref["input"],
                        "heard": heard,
                        "audio": file_hash(wav),
                        "grounded": turns,
                        "score": outcome(
                            r["field"], gold, heard, events, r.get("question_end_s")
                        ),
                    }
                )
        out = dest / "turns.json"
        write_json(out, trials)
        records[str(key)] = file_hash(out)
        summaries.extend(trials)
    write_json(
        ROOT / "results/clock-roles-spoken-status.json",
        {
            "learned": file_hash(source),
            "weights": engine.checkpoints,
            "code": file_hash(Path(__file__)),
            "intervention": "gold sentence authority on nonempty READ, learned field and exact-value pointers",
            "scores": summarize(summaries),
            "exact_transcript": sum(t["score"]["exact_words"] for t in summaries),
            "books": records,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "spoken-status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.device)
