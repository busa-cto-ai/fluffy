"""Score trajectories and free-running English waveforms separately."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from experiments.phase_b.b3_evidence.code.data import ROOT as B3
from experiments.phase_b.b3_evidence.code.evaluate import (
    ORIGINAL,
    sound,
    transcript_fact,
)
from src.admission import file_hash
from src.codec import FRAME, RATE

from .session import Engine, Session

# Evaluation keys remain outside the inference and training code.
REPLAY_INPUTS = Path(__file__).resolve().parents[1] / "data/replay"
QUESTIONS = {
    "hours": (
        B3 / "data/friday-only/fridays.wav",
        "office hours",
        "h17",
        "q62",
        "seven",
        "eleven",
    ),
    "badge": (ORIGINAL / "pickup.wav", "office badge", "d93", "a08", "east", "west"),
    "access": (
        ORIGINAL / "access.wav",
        "visitor code",
        "f42",
        "m51",
        "R-4017",
        "R-4107",
    ),
    "light": (
        REPLAY_INPUTS / "b3-awb-light-0.wav",
        "signal light",
        "x74",
        "b29",
        "red",
        "blue",
    ),
}
DIRECT = REPLAY_INPUTS / "b2-test-awb-00.wav"


def cases(handbook=None):
    if handbook:
        recorded = Path("datasets/evidence-panel-openai-v1")
        ids = (
            ("p18", "z34", "j55", "v48")
            if handbook == "confirmation"
            else ("w15", "c51", "m83", "t04")
        )
        for topic, source in zip(QUESTIONS, ids, strict=True):
            path, query, _, _, _, fact = QUESTIONS[topic]
            if topic != "light":
                path = (
                    recorded
                    / {
                        "hours": "friday.wav",
                        "badge": "pickup.wav",
                        "access": "access.wav",
                    }[topic]
                )
            yield topic + "-" + handbook, path, handbook, query, source, fact
        return
    for topic, (path, query, current, archive, first, second) in QUESTIONS.items():
        for profile in (
            "standard",
            "reversed",
            "shuffled",
            "alternate",
            "relabeled",
            "archive-only",
            "empty",
        ):
            missing = profile in ("archive-only", "empty")
            source = None if missing else archive if profile == "relabeled" else current
            fact = (
                "unknown"
                if missing
                else second
                if profile in ("alternate", "relabeled")
                else first
            )
            yield topic + "-" + profile, path, profile, query, source, fact
    yield "direct", DIRECT, "standard", None, None, "red"


def checks(events, query, source, fact, spoken, version):
    def of(kind):
        return [e for e in events if e["kind"] == kind]

    searches, reads, accepted, ready = map(
        of, ("search", "read", "accepted", "evidence_ready")
    )
    result = {
        "query": [e["query"] for e in searches] == ([query] if query else []),
        "source": [e["source"] for e in accepted] == ([source] if source else []),
        "read_count": len(reads) == len(ready) == int(bool(source)),
        "spoken": spoken == fact,
        "action_count": len(of("lookup")) == int(bool(query))
        and not of("tool_failure"),
    }
    if query and searches:
        s = searches[0]
        result["scope"] = (
            s["scope"] == "visitor-handbook" and len(s["candidates"]) <= s["limit"] == 4
        )
        result["search_request"] = [e["request"] for e in of("lookup")] == [
            s["request"]
        ]
    if source and searches and reads and accepted and ready and of("grounded"):
        s, r, a, p, g = (
            searches[0],
            reads[0],
            accepted[0],
            ready[0],
            of("grounded")[0],
        )
        candidates = s["candidates"]
        result["binding"] = (
            r["search_id"] == s["search_id"]
            and r["address"] == (r["search_id"] << 5 | r["doc_slot"])
            and 0 <= r["doc_slot"] < len(candidates)
            and a["section"] == r["section"] == "entry"
            and s["request"] < r["request"]
            and p["rows"] > 0
            and candidates[r["doc_slot"]]["source"]
            == source
            == r["source"]
            == p["source"]
            and a["version"] == r["version"] == p["version"] == version
            and a["request"] == p["request"] == r["request"]
        )
        result["causal"] = (
            s["tick"] < r["tick"] < a["tick"] < p["tick"] <= g["tick"]
            and len({e["revision"] for e in (s, r, a, p, g)}) == 1
        )
    elif source:
        result["causal"] = False
    if not source and query:
        result["abstain"] = len(of("no_read")) == 1 and [
            e["label"] for e in of("grounded")
        ] == ["unknown"]
    return result


def evaluate(out, device, handbook=None, *, model_dir=None):
    engine = Engine(device, model_dir=model_dir)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, path, profile, query, source, target in cases(handbook):
        session = Session(engine, profile)
        events = []
        blocks = []
        try:
            for frame in np.concatenate(
                [sound(path), np.zeros((55, FRAME), dtype="<i2")]
            ):
                _, pcm, ev = session.step(frame)
                blocks.append(pcm)
                events.extend(ev)
                if session.tools.future:
                    session.tools.future.result(timeout=10)
        finally:
            session.close()
        pcm = np.concatenate(blocks)
        active = np.flatnonzero(abs(pcm.astype(np.int32)) > 96)
        if len(active):
            pcm = np.pad(
                pcm[max(0, active[0] - FRAME) : active[-1] + FRAME], (0, RATE // 2)
            )
        wav = out / (name + ".wav")
        write_wav(wav, pcm)
        rows.append(
            {
                "case": name,
                "profile": profile,
                "input_sha256": file_hash(path),
                "expected_query": query,
                "expected_source": source,
                "target": target,
                "events": events,
                "waveform_sha256": file_hash(wav),
            }
        )
    transcribe = load_transcriber(Path("work/whisper-small.en"), device)
    for row in rows:
        heard = transcribe(out / (row["case"] + ".wav"))
        row["transcript"] = heard
        row["checks"] = checks(
            row["events"],
            row["expected_query"],
            row["expected_source"],
            row["target"],
            transcript_fact(heard),
            4
            if handbook == "reserved"
            else 3
            if handbook == "confirmation"
            else 2
            if row["profile"] in ("alternate", "relabeled")
            else 1,
        )
        print(
            row["case"],
            heard,
            [k for k, v in row["checks"].items() if not v],
            flush=True,
        )
    passed = sum(all(r["checks"].values()) for r in rows)
    (out / "report.json").write_text(
        json.dumps(
            {
                "checkpoints": engine.checkpoints,
                "passed": passed,
                "total": len(rows),
                "cases": rows,
            },
            indent=2,
        )
        + "\n"
    )
    return passed == len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--handbook", choices=("confirmation", "reserved"))
    p.add_argument("--model-dir", type=Path, help="Verified B4 inference weights directory")
    a = p.parse_args()
    raise SystemExit(0 if evaluate(a.out, a.device, a.handbook, model_dir=a.model_dir) else 1)
