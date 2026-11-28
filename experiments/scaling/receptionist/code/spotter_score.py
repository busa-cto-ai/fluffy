"""Verify the detected words against independent timestamps and the spoken handbook reply."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch

from src.admission import file_hash
from src.codec import FRAME, RATE

from .admission import verify_rows
from .callers import AcousticPolicy
from .carrier_errors import value_words
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .listener_review import read
from .measure import tokens
from .paraphrase_audio import replay
from .reasoning_data import BASE
from .spotter_features import DESIGN
from .voice import read_pcm
from .weekday_fit import data
from .weekday_speakers import SPLITS, scripts
from .weekday_states import load, turns


def weights(run, arm):
    return (BASE if arm == "parent" else run / arm) / "listener.pt"


def annotate(run, device):
    from transformers import pipeline

    root = WORK / "callers" / SPLITS["position"]
    rows = read(root / "manifest.json")
    verify_rows(SPLITS["position"], "input", rows)
    path = WORK.parent / "whisper-small.en"
    decoder = pipeline(
        "automatic-speech-recognition",
        model=str(path),
        device=device,
        model_kwargs={"attn_implementation": "eager"},
    )
    out = {}
    for q in rows:
        result = decoder(
            str(root / q["wav"]),
            return_timestamps="word",
            generate_kwargs={"num_beams": 1, "do_sample": False, "max_new_tokens": 60},
        )
        days = [
            (tokens(w["text"])[0], w["timestamp"])
            for w in result["chunks"]
            if tokens(w["text"]) in [[d.lower()] for d in DAYS]
        ]
        span = None
        native_word = len(days) == 1 and days[0][0] == DAYS[q["day"]].lower()
        if native_word:
            a, b = days[0][1]
            pcm = read_pcm(root / q["wav"])
            frames = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
            start, end = turns(frames)[-1]
            if a is not None and b is not None and b > a:
                left, right = (
                    math.floor(a * RATE / FRAME) - start,
                    math.ceil(b * RATE / FRAME) - start,
                )
                if 0 <= left < right <= end - start:
                    span = [left, min(right + 2, end - start)]
        out[q["id"]] = {
            "wav": q["sha256"],
            "correct": native_word,
            "interval": span,
            "text": result["text"],
        }
    write_json(
        run / "position-word-times.json",
        {
            "rows": out,
            "model": file_hash(path / "model.safetensors"),
            "manifest": file_hash(root / "manifest.json"),
        },
    )


@torch.inference_mode()
def inspect(run, device):
    cfg = read(DESIGN)
    arms = ["parent", *cfg["arms"]]
    origin = load(weights(run, "parent"))
    if file_hash(weights(run, "parent")) != cfg["parent_sha256"]:
        raise ValueError("Unexpected parent")
    timing = read(run / "position-word-times.json")
    if timing["manifest"] != file_hash(
        WORK / "callers" / SPLITS["position"] / "manifest.json"
    ) or timing["model"] != file_hash(
        WORK.parent / "whisper-small.en/model.safetensors"
    ):
        raise ValueError("Independent transcription inputs changed")
    result = {}
    for arm in arms:
        state = load(weights(run, arm))
        if any(not torch.equal(v, state[k]) for k, v in origin.items()):
            raise ValueError("Frozen listener weights changed")
        model = AcousticPolicy.from_weights(state).to(device).eval()
        summary = {}
        predictions = []
        for part in ("retention", "diagnostic", "position"):
            x, n, _y, rows = data(run / (part + ".pt"), device)
            counts = defaultdict(Counter)
            for start in range(0, len(rows), 32):
                xx = x[start : start + 32]
                nn = n[start : start + 32]
                if model.weekday_spotter is None:
                    h = model.temporal_states(xx)
                    scores = model.readout(h, nn)[1]
                    ticks = torch.arange(xx.size(1), device=device)
                    frames = model.pool(h)[:, :, 1].masked_fill(
                        ticks >= nn[:, None], -torch.inf
                    )
                else:
                    fs = model.weekday_spotter.frames(xx, nn)
                    scores = fs.logsumexp(1)
                    frames = fs.gather(
                        2, scores.argmax(1)[:, None, None].expand(-1, fs.size(1), 1)
                    ).squeeze(2)
                for j, (peak, pred) in enumerate(
                    zip(
                        frames.argmax(1).tolist(),
                        scores.argmax(1).tolist(),
                        strict=True,
                    )
                ):
                    r = rows[start + j]
                    keys = ["all", r["speaker"], r.get("condition", "first_turn")]
                    if part == "position":
                        keys.append(("first", "middle", "last")[r["family"]])
                        keys.append(
                            "single_segment" if r["turns"] == 1 else "split_recording"
                        )
                        stamp = timing["rows"][r["id"]]
                        if stamp["wav"] != r["sha256"]:
                            raise ValueError(
                                "Weekday timestamp refers to different audio"
                            )
                        span = stamp["interval"]
                        predictions.append(
                            {
                                "id": r["id"],
                                "voice": r["speaker"],
                                "day": pred,
                                "gold": r["day"],
                                "site": r["site"],
                                "position": r["family"],
                                "frames": int(nn[j]),
                                "peak": peak,
                                "interval": span,
                            }
                        )
                    for key in keys:
                        m = counts[key]
                        m["correct"] += pred == r["day"]
                        m["n"] += 1
                        if part == "position" and span:
                            m["aligned"] += 1
                            m["peak_inside"] += span[0] <= peak < span[1]
            summary[part] = dict(counts)
        # Use a single time per voice inferred from other questions only.
        # Exclude every rendering of the scored script's site and day.
        for i, p in enumerate(predictions):
            if not p["interval"]:
                continue
            comparison = [
                q
                for j, q in enumerate(predictions)
                if j != i
                and q["voice"] == p["voice"]
                and (q["site"], q["gold"]) != (p["site"], p["gold"])
                and q["interval"]
            ]
            fixed = median(
                (q["interval"][0] + q["interval"][1] - 1) / 2 for q in comparison
            )
            m = summary["position"]["all"]
            m["fixed_time_inside"] += p["interval"][0] <= fixed < p["interval"][1]
        write_json(run / (arm + "-position-predictions.json"), predictions)
        result[arm] = {"weights": file_hash(weights(run, arm)), "scores": summary}
    write_json(
        ROOT / "results/weekday-spotter-listener.json",
        {
            "design": file_hash(DESIGN),
            "input_asr": sum(r["correct"] for r in timing["rows"].values()),
            "asr_weights": timing["model"],
            "manifest": timing["manifest"],
            "recordings": len(timing["rows"]),
            "arms": result,
        },
    )


def speech(run, include_grace):
    cfg = read(DESIGN)
    questions = {r["id"]: r for r in scripts("position")}
    prior = {}
    arms = {}
    cases = [(arm, 0) for arm in ["parent", *cfg["arms"]]]
    if include_grace:
        cases.extend([("parent", 2), ("utterance", 2)])
    for arm, grace in cases:
        key = arm + "-grace2" if grace else arm
        folder = run / key / "weekday-position"
        report = read(folder / "report.json")
        if report.get("endpoint_grace_ticks", 0) != grace:
            raise ValueError("Unexpected turn endpoint")
        if report["weights"] != {
            k: file_hash(weights(run, arm) if k == "listener" else BASE / (k + ".pt"))
            for k in ("voice", "retrieval", "reader", "listener")
        }:
            raise ValueError("Other components changed")
        predicted = {
            r["id"]: r for r in read(run / (arm + "-position-predictions.json"))
        }
        trials = defaultdict(dict)
        for line in (folder / "traces.jsonl").read_text().splitlines():
            r = json.loads(line)
            k = (r["question"], r["condition"])
            ref = [r["input_sha256"], r["expected"], r["expected_utterance"]]
            if key == "parent":
                prior[k] = ref
            if (
                ref != prior[k]
                or file_hash(folder / r["wav"]) != r["sha256"]
                or k[1] in trials[k[0]]
            ):
                raise ValueError("Changed or duplicated scored audio")
            trials[k[0]][k[1]] = r
        if trials.keys() != predicted.keys() or len(trials) != 90:
            raise ValueError("Incomplete cohort")
        scores = defaultdict(Counter)
        intent_errors = Counter()
        voice_errors = Counter()
        for q, p in predicted.items():
            rows = trials[q]
            if (
                set(rows) != {"original", "revised", "empty"}
                or rows["original"]["expected_utterance"]
                == rows["revised"]["expected_utterance"]
            ):
                raise ValueError("Missing or unmatched evidence intervention")
            question = questions[q]
            actual = rows["original"]["result"]
            wrong = []
            for slot, vocab in (("day", DAYS), ("site", SERVICES), ("field", FIELDS)):
                target = vocab[question[slot]]
                if actual.get(slot) != target:
                    wrong.append(f"{slot} {target} to {actual.get(slot)}")
            if wrong:
                intent_errors[", ".join(wrong)] += 1
            for c in ("original", "revised"):
                r = rows[c]
                if r["content_correct"] and not r["spoken_correct"]:
                    voice_errors[(r["expected_utterance"], r["transcript"])] += 1
            for name in ("all", ("first", "middle", "last")[p["position"]]):
                m = scores[name]
                m["recordings"] += 1
                m["complete_request"] += not wrong
                m["day"] += rows["original"]["result"].get("day") == DAYS[p["gold"]]
                m["single_lookup"] += all(
                    sum(e["kind"] == "lookup" for e in r["events"]) == 1
                    for r in rows.values()
                )
                m["one_grounded_reply"] += all(
                    r["turn_count"] == 1 for r in rows.values()
                )
                if not grace:
                    m["cached_day_agreement"] += all(
                        r["result"].get("day") == DAYS[p["day"]] for r in rows.values()
                    )
                for k in ("source_correct", "content_correct", "spoken_correct"):
                    m["both_" + k] += all(rows[c][k] for c in ("original", "revised"))
                m["both_values"] += all(
                    value_words(rows[c]["transcript"])
                    == value_words(rows[c]["expected_utterance"])
                    for c in ("original", "revised")
                )
                m["empty_spoken"] += rows["empty"]["spoken_correct"]
        if not grace and scores["all"]["cached_day_agreement"] != 90:
            raise ValueError("Offline weekday differs from streaming decision")
        arms[key] = {
            "scores": dict(scores),
            "request_errors": dict(intent_errors),
            "spoken_misses_after_correct_plan": [
                {"intended": a, "transcript": b, "calls": n}
                for (a, b), n in voice_errors.items()
            ],
            "endpoint_grace_ticks": grace,
            "trace": file_hash(folder / "traces.jsonl"),
            "weights": report["weights"],
        }
    filename = (
        "weekday-spotter-endpoint.json"
        if include_grace
        else "weekday-spotter-spoken.json"
    )
    write_json(ROOT / "results" / filename, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "action",
        choices=("annotate", "inspect", "speech", "parent", *read(DESIGN)["arms"]),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--grace",
        action="store_true",
        help="Allow two more quiet ticks before deciding",
    )
    p.add_argument(
        "--browser",
        action="store_true",
        help="Replay two paced weekday corrections with this listener",
    )
    a = p.parse_args()
    if a.browser:
        import asyncio

        from .weekday_duplex import audit, replay_browser

        if a.action not in ("parent", "utterance", "word_timed"):
            p.error("--browser requires a listener")
        folder = a.run / (a.action + "-grace2" if a.grace else a.action) / "duplex"
        grace = 2 if a.grace else 0
        if not folder.exists():
            asyncio.run(
                replay_browser(a.run, a.action, a.device, endpoint_grace_ticks=grace)
            )
        audit(a.run, a.action, endpoint_grace_ticks=grace, study="weekday-spotter")
    elif a.action == "annotate":
        annotate(a.run, a.device)
    elif a.action == "inspect":
        inspect(a.run, a.device)
    elif a.action == "speech":
        speech(a.run, a.grace)
    else:
        replay(
            a.run,
            a.action + "-grace2" if a.grace else a.action,
            a.device,
            weight=BASE / "reader.pt",
            listener=weights(a.run, a.action),
            panel="weekday-position",
            recordings=90,
            conditions=3,
            endpoint_grace_ticks=2 if a.grace else 0,
        )
