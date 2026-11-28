"""Replay human English branch-hour requests against independently changed handbooks."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME
from src.context import Pack

from .admission import verify_rows
from .callers import AcousticPolicy
from .carrier_errors import value_words
from .corpus import FIELDS, ROOT, WORK, write_json
from .field_pairs import SPLITS
from .hours_data import BOTH, HUMAN, TWIN
from .hours_fit import DESIGN, capture
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist, Session
from .voice import read_pcm
from .voice_text import UNKNOWN, reply
from .weekday_states import load

ARMS = ("parent-scoped", "learned-scoped", "learned-native", "always-scoped")


def handbooks():
    for cond, version, opening, closing in (
        ("original", 1, "07:40", "16:30"),
        ("revised", 2, "10:00", "12:50"),
        ("partial", 3, "07:40", None),
        ("empty", 4, None, None),
    ):
        full, gold = catalogue("development", 731023, version)
        source = gold[0][0]
        docs = []
        for doc in full.docs.values():
            if not opening or doc["title"] != "Office visitor schedule":
                continue
            body = doc["sections"]["entry"]
            if doc["id"] == source:
                prefix = body.split("your day.", 1)[0]
                if len(prefix) == len(body):
                    raise ValueError("Missing standard handbook prefix")
                body = (
                    prefix
                    + "your day. Standard weekday arrangements: opening at "
                    + opening
                )
                if closing:
                    body += ", closing at " + closing
                body += ", go to room 376."
            docs.append(dict(doc, sections={"entry": body}))
        pack = Pack({"scope": full.scope, "documents": docs})
        ref = {}
        if docs:
            body = pack.docs[source]["sections"]["entry"]
            for field, val in zip(FIELDS[:2], (opening, closing), strict=True):
                if val:
                    start = body.index(val)
                    ref[field] = {"value": val, "span": [start, start + len(val)]}
                else:
                    ref[field] = None
        yield (
            cond,
            pack,
            {
                "source": source if docs else None,
                "version": version if docs else None,
                "spans": ref,
                "text": " ".join((reply(0, opening), reply(1, closing)))
                if opening and closing
                else UNKNOWN,
            },
        )


def panels():
    documented = read(HUMAN)
    human = [
        (r, WORK / "human-fields/clips" / (r["id"] + ".wav"))
        for r in documented["rows"]
    ]
    if len(human) != len({r["speaker"] for r, _ in human}) or any(
        file_hash(p) != r["wav_sha256"] or r["language"] != "en" for r, p in human
    ):
        raise ValueError("Changed human caller panel")
    yield "human", human
    for name, split in (("respoken", TWIN), ("single", SPLITS["paired"])):
        root = WORK / "callers" / split
        rows = read(root / "manifest.json")
        verify_rows(split, "input", rows)
        if name == "respoken" and [(r["id"], r["text"]) for r in rows] != [
            (r["id"], r["text"].replace("[noise]", "").strip()) for r, _ in human
        ]:
            raise ValueError("Respoken wording does not match the human panel")
        yield name, [(r, root / r["wav"]) for r in rows]


@torch.inference_mode()
def recognition(engine, inventories, cfg, asr, out):
    records = []
    for panel, sources in inventories.items():
        for r, path in sources:
            decisions = capture(engine, read_pcm(path), cfg["endpoint_grace_ticks"])
            turns = []
            for states in decisions:
                n = torch.tensor([len(states)], device=engine.device)
                h = states[None].to(engine.device)
                site, _, field = engine.listener.readout(h, n)
                val = float(engine.listener.hours(h, n).item())
                turns.append(
                    {
                        "gate": val,
                        "parent": int(field.argmax()),
                        "learned": BOTH if val > 0 else int(field.argmax()),
                        "site": int(site.argmax()),
                    }
                )
            records.append(
                {
                    "panel": panel,
                    "id": r["id"],
                    "input_sha256": file_hash(path),
                    "field": r.get("field", BOTH),
                    "turns": turns,
                    "input_asr": asr(path) if panel == "human" else None,
                }
            )
    write_json(out / "recognition.json", records)
    scores = {}
    for panel in inventories:
        group = [r for r in records if r["panel"] == panel]
        scores[panel] = {
            "total": len(group),
            "endpoints": dict(Counter(len(r["turns"]) for r in group)),
        }
        for key in ("parent", "learned", "always"):
            selected = [
                (r["field"], BOTH if key == "always" else r["turns"][-1][key])
                for r in group
                if r["turns"]
            ]
            scores[panel][key] = {
                "last_field_correct": sum(a == b for a, b in selected),
                "last_field_both": sum(b == BOTH for a, b in selected),
            }
        if panel == "human":
            scores[panel]["incoming_asr_branch_and_hours"] = sum(
                {"branch", "hours"} <= set(tokens(r["input_asr"])) for r in group
            )
    return scores


def controlled_slots(native, mode, seq):
    site, day, field, *states = native(seq)
    if mode.endswith("-scoped"):
        site = torch.zeros_like(site)
        site[:, 0] = 1
    if mode == "always-scoped":
        field = site.new_zeros((1, BOTH + 1))
        field[:, BOTH] = 1
    return (site, day, field, *states)


@torch.inference_mode()
def replay(engine, pack, pcm, grace):
    frames = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
    silence = np.zeros(FRAME, dtype="<i2")
    out, events = [], []
    scene = Session(engine, pack, endpoint_grace_ticks=grace)
    try:
        for tick in range(len(frames) + 160):
            _, sound, ev = scene.step(frames[tick] if tick < len(frames) else silence)
            events.extend(
                e for e in ev if e["kind"] in ("grounded", "lookup", "interrupt")
            )
            out.append(sound)
            if scene.pending is not None:
                scene.pending.result(timeout=60)
            if (
                tick >= len(frames) + 6
                and scene.pending is None
                and scene.stream is None
            ):
                break
        else:
            raise ValueError("Spoken reply exceeded replay budget")
    finally:
        scene.close()
    return np.concatenate(out), events


def score(heard, events, gold):
    answers = [e for e in events if e["kind"] == "grounded"]
    result = answers[-1] if answers else {}
    supported = gold["text"] != UNKNOWN
    bound = bool(result) and all(
        result.get(k) == gold[k] for k in ("source", "version")
    )
    return {
        "turns": len(answers),
        "one_turn": len(answers) == 1,
        "source_version": bound,
        "two_spans": bool(
            supported and bound and result.get("field_evidence") == gold["spans"]
        ),
        "planned": result.get("label") == gold["text"],
        "audible": value_words(heard) == value_words(gold["text"])
        if supported
        else abstains(heard),
        "exact_sentence": tokens(heard) == tokens(gold["text"])
        if supported
        else abstains(heard),
        "abstained": abstains(heard),
    }


def score_signal(pcm, asr, cache, folder):
    audible = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 32)
    if not len(audible):
        return ""
    signal = np.pad(pcm[max(0, audible[0] - FRAME) : audible[-1] + FRAME], (0, 12000))
    digest = hashlib.sha256(signal.tobytes()).hexdigest()
    if digest not in cache:
        path = folder / (digest + ".wav")
        write_wav(path, signal)
        cache[digest] = asr(path)
    return cache[digest]


def evaluate(run, device):
    cfg = read(DESIGN)
    selected = run / "listener.pt"
    if (
        file_hash(selected)
        != read(ROOT / "results/human-hours-training.json")["listener"]
    ):
        raise ValueError("Unexpected hours listener")
    engine = Receptionist(
        selected,
        BASE / "retrieval.pt",
        BASE / "reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    parent = AcousticPolicy.from_weights(load(BASE / "listener.pt")).to(device).eval()
    learned = engine.listener
    native = engine.slots
    inventories = dict(panels())
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    out = run / "spoken"
    out.mkdir(exist_ok=True)
    asr_dir = out / "asr-input"
    asr_dir.mkdir(exist_ok=True)
    scores = recognition(engine, inventories, cfg, asr, out)
    conditions = list(handbooks())
    records = []
    transcripts = {}
    provenance = {
        "script": file_hash(Path(__file__)),
        "session": file_hash(Path(__file__).with_name("session.py")),
        "design": file_hash(DESIGN),
        "human": file_hash(HUMAN),
        "weights": engine.checkpoints,
        "parent": file_hash(BASE / "listener.pt"),
    }
    marker = out / "provenance.json"
    if marker.exists() and read(marker) != provenance:
        raise ValueError("Use a new output directory for a changed evaluation")
    write_json(marker, provenance)
    for mode in ARMS:
        engine.listener = parent if mode == "parent-scoped" else learned
        engine.slots = lambda seq, mode=mode: controlled_slots(native, mode, seq)
        directory = out / mode
        directory.mkdir(exist_ok=True)
        for r, path in inventories["human"]:
            target = directory / (r["id"] + ".json")
            if target.exists():
                records.extend(read(target))
                continue
            pcm = read_pcm(path)
            call = []
            for condition, pack, gold in conditions:
                sound, events = replay(engine, pack, pcm, cfg["endpoint_grace_ticks"])
                heard = score_signal(sound, asr, transcripts, asr_dir)
                wav = directory / (r["id"] + "-" + condition + ".wav")
                write_wav(wav, sound)
                call.append(
                    {
                        "id": r["id"],
                        "input_sha256": r["wav_sha256"],
                        "condition": condition,
                        "arm": mode,
                        "gold": gold,
                        "events": events,
                        "transcript": heard,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                        "scores": score(heard, events, gold),
                    }
                )
            tmp = target.with_suffix(".partial")
            write_json(tmp, call)
            tmp.replace(target)
            records.extend(call)
        print("Completed", mode, flush=True)
    totals = {}
    for arm in ARMS:
        totals[arm] = {}
        for condition, _, _ in conditions:
            subset = [
                r["scores"]
                for r in records
                if (r["arm"], r["condition"]) == (arm, condition)
            ]
            totals[arm][condition] = {
                "total": len(subset),
                **{k: sum(r[k] for r in subset) for k in subset[0] if k != "turns"},
            }
        pair = [
            {
                r["id"]
                for r in records
                if r["arm"] == arm
                and r["condition"] == c
                and r["scores"]["audible"]
                and r["scores"]["two_spans"]
            }
            for c in ("original", "revised")
        ]
        totals[arm]["both_editions_spans_and_spoken"] = len(set.intersection(*pair))
    sample = [
        r
        for r in records
        if r["id"] == inventories["human"][0][0]["id"] and r["arm"] == "learned-scoped"
    ]
    report = {
        "recognition": scores,
        "spoken": totals,
        "trials": len(records),
        "provenance": provenance,
        "example": sample,
    }
    write_json(ROOT / "results/human-hours-spoken.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    evaluate(args.run, args.device)
