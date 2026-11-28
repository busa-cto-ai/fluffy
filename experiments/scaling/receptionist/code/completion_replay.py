"""Compare turn-completion policies on the same receptionist recordings and handbooks."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS
from src.admission import file_hash
from src.codec import FRAME

from .carrier_errors import value_words
from .completion_training import voiced_frames
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .listener_review import read
from .paraphrase_audio import replay
from .reasoning_data import BASE
from .voice import read_pcm
from .weekday_speakers import SPLITS

FIXED = Path("runs/receptionist-weekday-spotter-01")


def assess(run):
    src = WORK / "callers" / SPLITS["position"]
    questions = {r["id"]: r for r in read(src / "manifest.json")}
    targets = {}
    for q in questions.values():
        pcm = read_pcm(src / q["wav"])
        if file_hash(src / q["wav"]) != q["sha256"]:
            raise ValueError("Caller WAV changed")
        fr = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
        active = voiced_frames(fr)
        chunks = np.split(active, np.flatnonzero(np.diff(active) > QUIET_TICKS) + 1)
        targets[q["id"]] = [int(c[-1]) + QUIET_TICKS for c in chunks]
    comparison = {}
    frozen = {}
    for name, folder in (
        ("320ms", FIXED / "parent"),
        ("480ms", FIXED / "parent-grace2"),
        ("duration", run / "duration"),
        ("acoustic", run / "acoustic"),
    ):
        panel = folder / "weekday-position"
        report = read(panel / "report.json")
        expected = {
            k: file_hash(BASE / (k + ".pt"))
            for k in ("listener", "reader", "retrieval", "voice")
        }
        if name in ("duration", "acoustic"):
            expected["completion"] = file_hash(folder / "completion.pt")
        if report["weights"] != expected or report.get("endpoint_grace_ticks", 0) != (
            2 if name == "480ms" else 0
        ):
            raise ValueError("Wrong panel components or turn policy")
        by_question = defaultdict(dict)
        for line in (panel / "traces.jsonl").read_text().splitlines():
            r = json.loads(line)
            k = r["question"], r["condition"]
            sig = [r["input_sha256"], r["expected"], r["expected_utterance"]]
            if name == "320ms":
                frozen[k] = sig
            if (
                sig != frozen[k]
                or r["condition"] in by_question[r["question"]]
                or file_hash(panel / r["wav"]) != r["sha256"]
            ):
                raise ValueError("Mismatched or repeated trial")
            by_question[k[0]][k[1]] = r
        if by_question.keys() != questions.keys():
            raise ValueError("Incomplete question cohort")
        m = Counter()
        groups = defaultdict(Counter)
        for qid, conditions in by_question.items():
            if set(conditions) != {"original", "revised", "empty"}:
                raise ValueError("Missing handbook intervention")
            q = questions[qid]
            ticks = targets[qid]
            r = conditions["original"]
            ev = r["events"]
            lookups = [e["tick"] for e in ev if e["kind"] == "lookup"]
            if name in ("duration", "acoustic"):
                flags = [
                    (e["tick"], e["commit"])
                    for e in ev
                    if e["kind"] == "turn_completion"
                ]
                if [tick for tick, _ in flags] != ticks:
                    raise ValueError("Gate did not run at each causal opportunity")
            m["recordings"] += 1
            m["one_lookup"] += len(lookups) == 1
            m["internal_pauses"] += len(ticks) - 1
            m["internal_pauses_kept"] += sum(tick not in lookups for tick in ticks[:-1])
            m["final_committed_at_320ms"] += lookups[-1] == ticks[-1]
            m["day"] += r["result"]["day"] == DAYS[q["day"]]
            m["complete_request"] += all(
                r["result"][k] == v[q[k]]
                for k, v in (("day", DAYS), ("field", FIELDS), ("site", SERVICES))
            )
            both = [conditions[c] for c in ("original", "revised")]
            if both[0]["expected_utterance"] == both[1]["expected_utterance"]:
                raise ValueError("Revision did not change the target")
            m["both_sources"] += all(v["source_correct"] for v in both)
            m["both_values"] += all(
                value_words(v["transcript"]) == value_words(v["expected_utterance"])
                for v in both
            )
            m["both_sentences"] += all(v["spoken_correct"] for v in both)
            m["empty_abstained"] += conditions["empty"]["spoken_correct"]
            group = groups[q["speaker"]]
            group["recordings"] += 1
            group["single_lookup"] += len(lookups) == 1
        comparison[name] = {
            "scores": dict(m),
            "callers": dict(groups),
            "trace": file_hash(panel / "traces.jsonl"),
            "weights": expected,
        }
    write_json(ROOT / "results/turn-completion-spoken.json", comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("acoustic", "duration", "summary"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.action == "summary":
        assess(a.run)
    else:
        replay(
            a.run,
            a.action,
            a.device,
            weight=BASE / "reader.pt",
            listener=BASE / "listener.pt",
            panel="weekday-position",
            recordings=90,
            conditions=3,
            completion=a.run / a.action / "completion.pt",
        )
