"""Replay fixed microphone histories under text swaps, distractors, and withholding."""

import argparse
import json
import re
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber, normalize
from src.admission import Admission, file_hash
from src.codec import FRAME, RATE

from .data import NOTES, ROOT, TOPICS
from .session import Engine, Session

ORIGINAL = Path("datasets/evidence-panel")
GENERATED = Path("work/b3-data/test")


def sound(path):
    Admission().prompt(path, {"evaluation", "test"})
    with wave.open(str(path)) as w:
        if w.getparams()[:3] != (1, 2, RATE):
            raise ValueError("Expected 24 kHz mono PCM16")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return np.pad(x, (0, (-len(x)) % FRAME)).reshape(-1, FRAME)


def note(topic, value):
    return NOTES[topic]["heldout"].format(value)


def transcript_fact(text):
    words = normalize(text).split()
    facts = set()
    if "know" in words and any(w in words for w in ("not", "don", "don't")):
        facts.add("unknown")
    number_words = {"four": "4", "one": "1", "oh": "0", "zero": "0", "seven": "7"}
    digit_words = [number_words.get(w, w) for w in words]
    digits = "".join(re.findall(r"\d", " ".join(digit_words)))
    code = bool(re.search(r"\b(?:r|are)\b|\br\s*\d", text.lower()))
    if code:
        if digits not in ("4017", "4107"):
            return None
        facts.add("R-" + digits)
    for w in words:
        if w in {"east", "west", "blue", "red", "eleven", "11"} or (
            not code and w in {"seven", "7"}
        ):
            facts.add({"7": "seven", "11": "eleven"}.get(w, w))
    return facts.pop() if len(facts) == 1 else None


def cases(confirmation=False):
    recorded = Path("datasets/evidence-panel-openai-v1") if confirmation else ORIGINAL
    templates = (
        json.loads((ROOT / "data/confirmation.json").read_text())
        if confirmation
        else {t: NOTES[t]["heldout"] for t in TOPICS}
    )
    paths = {
        "hours": recorded / "friday.wav",
        "badge": recorded / "pickup.wav",
        "access": recorded / "access.wav",
        "light": GENERATED / "b3-awb-light-0.wav",
    }
    for i, topic in enumerate(TOPICS):
        distract = TOPICS[(i + 1) % len(TOPICS)]
        other = note(distract, NOTES[distract]["values"][0])
        for variant, value in enumerate(NOTES[topic]["values"]):
            pair = [templates[topic].format(value), other]
            yield f"{topic}-{variant}", [paths[topic]], pair, value
            if confirmation:
                yield f"{topic}-{variant}-reordered", [paths[topic]], pair[::-1], value
        yield f"{topic}-withheld", [paths[topic]], [], "unknown"
        yield f"{topic}-irrelevant", [paths[topic]], [other], "unknown"
    for topic in ("hours", "badge"):
        yield (
            "followup-" + topic,
            [paths[topic], GENERATED / "b3-awb-repeat-0.wav"],
            [note("hours", "eleven"), note("badge", "west")],
            ("eleven" if topic == "hours" else "west"),
        )


def challenge_cases(transfer=False, mirrored=False):
    # Fixed after paired training. Both alternatives occur in the SAME excerpt.
    templates = {
        "hours": "At {} on Fridays the office opens. At {other} it opens on Mondays.",
        "badge": "Collect badges at the {} entrance. For returns use the {other} entrance.",
        "access": "Visitors use {}. Staff members use {other}.",
        "light": "Find the {} lamp. Ignore the {other} lamp.",
    }
    if transfer:
        templates = {
            "hours": "On Tuesday the opening hour is {other}. When Friday comes, the doors open at {}.",
            "badge": "For a refund go to the {other} desk. Your badge awaits at the {} entrance.",
            "access": "The staff keypad accepts {other}. The visitor keypad accepts {}.",
            "light": "Leave the {other} lamp alone. Pick the {} lamp.",
        }
    if mirrored:
        templates = {
            "hours": "The building opens at {} on Friday mornings. On Saturdays the opening hour is {other}.",
            "badge": "Visitor badges are available through the {} entrance. Refunds are processed at the {other} desk.",
            "access": "The access code for visitors is {}. The code for employees is {other}.",
            "light": "The guide asks you to find a {} light. Skip the {other} light.",
        }
    recorded = Path("datasets/evidence-panel-openai-v1")
    paths = {
        "hours": recorded / "friday.wav",
        "badge": recorded / "pickup.wav",
        "access": recorded / "access.wav",
        "light": GENERATED / "b3-awb-light-0.wav",
    }
    for topic, template in templates.items():
        first, second = NOTES[topic]["values"]
        for value, other in [(first, second), (second, first)]:
            yield (
                topic + "-" + value,
                [paths[topic]],
                [template.format(value, other=other)],
                value,
            )
            if mirrored:
                sentences = template.format(value, other=other).split(". ")
                reversed_text = sentences[1] + " " + sentences[0] + "."
                yield (
                    topic + "-" + value + "-reversed",
                    [paths[topic]],
                    [reversed_text],
                    value,
                )


def render(engine, paths, texts, dest):
    session = Session(engine)
    events = []
    pieces = []
    try:
        session.supply(texts)
        # Equal prefix silence for all variants. Real-time publication is measured in the browser.
        session.notes.future.result(timeout=10)
        for path in paths:
            pieces = []
            for frame in np.concatenate(
                [sound(path), np.zeros((40, FRAME), dtype="<i2")]
            ):
                _, output, step = session.step(frame)
                events.extend(step)
                pieces.append(output)
        pcm = np.concatenate(pieces)
        edge = np.flatnonzero(abs(pcm.astype(np.int32)) > 96)
        if len(edge):
            pcm = np.pad(
                pcm[max(0, edge[0] - FRAME) : edge[-1] + FRAME], (0, RATE // 2)
            )
        write_wav(dest, pcm)
    finally:
        session.close()
    return events


def panel_cases(panel):
    if panel in ("primary", "confirmation"):
        return cases(panel == "confirmation")
    return challenge_cases(transfer=panel == "transfer", mirrored=panel == "mirrored")


def evaluate(reader, audio, out, device, voice, route, panel):
    out.mkdir(parents=True, exist_ok=False)
    engine = Engine(reader, audio, device, voice, route)
    rows = []
    for name, paths, texts, target in panel_cases(panel):
        wav = out / (name + ".wav")
        events = render(engine, paths, texts, wav)
        rows.append(
            {
                "case": name,
                "input_sha256": [file_hash(p) for p in paths],
                "texts": texts,
                "target": target,
                "events": events,
                "output_sha256": file_hash(wav),
            }
        )
    asr = load_transcriber(Path("work/whisper-small.en"), device)
    for row in rows:
        heard = asr(out / (row["case"] + ".wav"))
        row.update(transcript=heard, spoken_fact=transcript_fact(heard))
        print(
            row["case"],
            [e["label"] for e in row["events"] if e["kind"] == "grounded"],
            heard,
            flush=True,
        )
    (out / "report.json").write_text(
        json.dumps(
            {
                "encoder": engine.encoder,
                "panel": panel,
                "checkpoints": engine.checkpoints,
                "reader": file_hash(reader),
                "correct": sum(r["spoken_fact"] == r["target"] for r in rows),
                "cases": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audio", type=Path, default=Path("runs/b3-audio-01"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--voice", type=Path)
    p.add_argument("--route", type=Path)
    choice = p.add_mutually_exclusive_group()
    for name in ("confirmation", "challenge", "transfer", "mirrored"):
        choice.add_argument("--" + name, dest="panel", action="store_const", const=name)
    p.set_defaults(panel="primary")
    a = p.parse_args()
    evaluate(a.reader, a.audio, a.out, a.device, a.voice, a.route, a.panel)
