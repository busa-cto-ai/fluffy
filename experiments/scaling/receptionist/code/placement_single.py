"""Ask separately for opening and closing on residual withdrawn-field errors."""

import argparse
import hashlib
from functools import partial
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, READER, inputs, outcome
from .session import Receptionist
from .telephone_eval import path_for
from .telephone_views_eval import panels
from .telephone_views_reader import move_status
from .voice import read_pcm


def probe(run, device):
    written = read(ROOT / "results/authority-placement-written.json")
    records = run / "field-decisions.json"
    if file_hash(records) != written["decisions"]:
        raise ValueError("Mismatched reader decisions")
    wrong = {
        (r["book"], r["edit"], r["layout"]): r["body_sha256"]
        for r in read(records)
        if r["panel"] == "earlier-calls"
        and any(
            g is None and p is not None
            for g, p in zip(r["gold"], r["predicted"]["paired"], strict=True)
        )
    }
    prompts = [(r, path) for r, path in inputs("synthetic") if r["site"] == 0]
    if {r["field"] for r, _ in prompts} != {"opening", "closing"} or len(prompts) != 2:
        raise ValueError("Expected one office recording per field")
    cases = []
    for _, row, _, edits, _ in panels(True):
        for (book, edit, layout), digest in wrong.items():
            if row["id"] != book:
                continue
            _, pack, ref = next(t for t in edits if t[0] == edit)
            changed = move_status(pack, ref) if layout == "moved" else (pack, ref)
            text = changed[0].docs[changed[1]["source"]]["sections"]["entry"]
            if hashlib.sha256(text.encode()).hexdigest() != digest:
                raise ValueError("Different targeted body")
            empty = next(t for t in edits if t[0] == "empty")
            cases.extend(
                [(book, edit + "-" + layout, *changed), (book, "empty", *empty[1:])]
            )
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    folder = run / "single-field"
    scans = folder / "asr-input"
    scans.mkdir(parents=True, exist_ok=True)
    report, cache = {}, {}
    for arm, reader in (("parent", READER), ("paired", run / "paired/reader.pt")):
        engine = Receptionist(
            path_for(PARENT_RUN, "lexical"),
            BASE / "retrieval.pt",
            reader,
            BASE / "voice.pt",
            device,
            reader_query="top1",
            assets=BASE,
        )
        engine.slots = partial(controlled_slots, engine.slots, "learned-scoped")
        rows = []
        for book, edition, pack, ref in cases:
            for r, path in prompts:
                if r["language"] != "en" or r["wav_sha256"] != file_hash(path):
                    raise ValueError("Caller recording differs")
                sound, events = replay(engine, pack, read_pcm(path), 2)
                wav = folder / f"{arm}-{book}-{edition}-{r['field']}.wav"
                write_wav(wav, sound)
                heard = score_signal(sound, asr, cache, scans)
                rows.append(
                    {
                        "book": book,
                        "edit": edition,
                        "requested": r["field"],
                        "input": file_hash(path),
                        "heard": heard,
                        "score": outcome(r["field"], ref, heard, events),
                        "audio": file_hash(wav),
                        "grounded": [e for e in events if e["kind"] == "grounded"],
                    }
                )
        report[arm] = {"weights": engine.checkpoints, "rows": rows}
    write_json(
        ROOT / "results/authority-placement-single-field.json",
        {
            "selection": "All earlier caller layouts in which the paired reader returned a value for a withdrawn field",
            "decisions": file_hash(records),
            "scope": "office supplied",
            "code": file_hash(Path(__file__)),
            "arms": report,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    probe(a.run, a.device)
