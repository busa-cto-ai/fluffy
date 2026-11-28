"""Intervene on the retrieved corpus while replaying the same English microphone signal."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .admission import SPEECH_FOLDERS
from .bundle import add_model_arguments, load
from .corpus import WORK, write_json
from .measure import abstains, edits, prosody, tokens
from .panel import cases, weekday_cases
from .passage_context import answerability_cases, passage_cases, status_cases
from .session import Session
from .voice import read_pcm
from .voice_text import UNKNOWN, reply


@torch.inference_mode()
def evaluate(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    engine, default_folder = load(args)
    folder = args.speech_folder or default_folder
    if args.model_dir is not None and folder != default_folder:
        raise ValueError("The reference voice inventory must match the bundle")
    speak = engine.speaker is not None
    caller_split = args.split
    if args.panel == "proposal-verification":
        from .proposal_data import CALLERS

        caller_split = CALLERS
    elif args.panel == "field-pairs":
        from .field_pairs import SPLITS

        caller_split = SPLITS["paired"]
    elif args.panel in ("weekday-speakers", "weekday-fronted", "weekday-position"):
        from .weekday_speakers import SPLITS

        caller_part = {
            "weekday-speakers": "fresh",
            "weekday-fronted": "fronted",
            "weekday-position": "position",
        }[args.panel]
        caller_split = SPLITS[caller_part]
    root = WORK / "callers" / caller_split
    recorded = {r["id"]: r for r in json.loads((root / "manifest.json").read_text())}
    starts = {}
    ref_root = WORK / folder / args.split
    refs = (
        {
            r["text"]: ref_root / r["wav"]
            for r in json.loads((ref_root / "manifest.json").read_text())
        }
        if speak
        else {}
    )
    if speak:
        refs[UNKNOWN] = next(
            ref_root.parent / "train" / r["wav"]
            for r in json.loads((ref_root.parent / "train/manifest.json").read_text())
            if r["text"] == UNKNOWN
        )
    traces = []
    if args.panel == "answerability":
        panel = answerability_cases(args.split)
    elif args.panel == "wording-transfer":
        from .status_alignment_audio import cases as wording_cases

        panel = wording_cases(args.split)
    elif args.panel == "support-deletion":
        from .support_audio import cases as deletion_cases

        panel = deletion_cases(args.split)
    elif args.panel == "wording-scale":
        from .wording_scale_data import audio_cases

        panel = audio_cases(args.split)
    elif args.panel == "paraphrase-agreement":
        from .paraphrase_data import audio_cases

        panel = audio_cases(args.split)
    elif args.panel == "proposal-verification":
        from .admission import verify_rows
        from .proposal_data import audio_cases

        verify_rows(caller_split, "input", list(recorded.values()))
        panel = audio_cases(args.split)
    elif args.panel == "field-pairs":
        from .admission import verify_rows
        from .field_pairs import cases as field_cases
        from .field_pairs import verify_originals

        verify_originals()
        verify_rows(caller_split, "input", list(recorded.values()))
        panel = field_cases(args.split)
    elif args.panel in ("weekday-speakers", "weekday-fronted", "weekday-position"):
        from .admission import verify_rows
        from .weekday_speakers import fresh_cases

        verify_rows(caller_split, "input", list(recorded.values()))
        panel = fresh_cases(args.split, caller_part)
    elif args.panel == "local-rule-revision":
        from .local_revision import cases as partial_revisions

        panel = partial_revisions(args.split)
    elif args.panel == "interleaved-rules":
        from .fact_rank_data import DESIGN, passages
        from .status_alignment_audio import paired_calls

        panel = paired_calls(
            args.split,
            passages("fresh", "interleaved"),
            json.loads(DESIGN.read_text())["fresh"]["markers"],
        )
    elif args.panel == "passage-status":
        panel = status_cases(args.split)
    elif args.panel == "passage-context":
        panel = passage_cases(args.split)
    elif args.panel == "weekdays":
        panel = weekday_cases(args.split)
    else:
        panel = cases(args.split, args.recordings)
    for question, condition, pack, gold in panel:
        row = recorded[question["id"]]
        path = root / row["wav"]
        if question["id"] not in starts:
            assert file_hash(path) == row["sha256"]
            pcm = read_pcm(path)
            frames = np.pad(pcm, (0, (-len(pcm)) % FRAME)).reshape(-1, FRAME)
            starts[question["id"]] = frames
        frames = starts[question["id"]]
        scene = Session(engine, pack, endpoint_grace_ticks=args.endpoint_grace_ticks)
        events = []
        output = []
        try:
            if not speak:
                # Same clock and turn detector as the audio run; only suppress wave generation.
                def decision(seq, pack=pack, scene=scene):
                    text, trace = engine.ground(pack, engine.slots(seq), scene.tick)
                    return [{"kind": "grounded", "label": text, **trace}]

                scene.decide = decision
            silence = np.zeros(FRAME, dtype="<i2")
            for tick in range(len(frames) + 140):
                _, sound, ev = scene.step(
                    frames[tick] if tick < len(frames) else silence
                )
                events.extend(ev)
                output.append(sound)
                # Functional replay waits for the true worker (timing is measured in a separate paced run).
                if scene.pending is not None:
                    scene.pending.result(timeout=60)
                if (
                    tick >= len(frames)
                    and scene.pending is None
                    and scene.stream is None
                ):
                    break
        finally:
            scene.close()
        turns = [e for e in events if e["kind"] == "grounded"]
        result = turns[-1] if turns else {}
        expected = gold["evidence"]
        wanted = reply(row["field"], expected["value"] if expected else None)
        item = {
            "question": question["id"],
            "caller_text": question["text"],
            "condition": condition,
            "input_sha256": row["sha256"],
            "expected": gold,
            "expected_utterance": wanted,
            "result": result,
            "turn_count": len(turns),
            "events": events,
        }
        if speak:
            wav = out / f"{row['id']}-{condition}.wav"
            write_wav(wav, np.concatenate(output))
            item.update(wav=wav.name, sha256=file_hash(wav))
            if wanted in refs:
                item["prosody"] = prosody(
                    np.concatenate(output), read_pcm(refs[wanted])
                )
        traces.append(item)
        if len(traces) % 35 == 0:
            print("replayed", len(traces), flush=True)
    if speak:
        asr = load_transcriber(WORK.parent / "whisper-small.en", args.device)
        transcripts = {}
        for item in traces:
            wav = out / item["wav"]
            signal = read_pcm(wav)
            audible = np.flatnonzero(np.abs(signal.astype(np.int32)) > 32)
            scored = (
                signal
                if not len(audible)
                else np.pad(
                    signal[max(0, audible[0] - FRAME) : audible[-1] + FRAME], (0, 12000)
                )
            )
            digest = hashlib.sha256(scored.tobytes()).hexdigest()
            if digest not in transcripts:
                scored_wav = out / "asr-input" / (digest + ".wav")
                scored_wav.parent.mkdir(exist_ok=True)
                write_wav(scored_wav, scored)
                transcripts[digest] = asr(scored_wav)
            item["scored_pcm_sha256"] = digest
            item["transcript"] = transcripts[digest]
            expected = tokens(item["expected_utterance"])
            actual = tokens(item["transcript"])
            item["word_errors"] = edits(expected, actual)
            item["reference_words"] = len(expected)
            item["spoken_correct"] = (
                expected == actual
                if item["expected_utterance"] != UNKNOWN
                else abstains(item["transcript"])
            )
    groups = defaultdict(list)
    for r in traces:
        actual = r["result"]
        gold = r["expected"]
        r["source_correct"] = (
            actual.get("source") == gold["source"]
            and actual.get("version") == gold["version"]
            and bool(actual)
        )
        evidence = actual.get("evidence")
        key = gold["evidence"]
        r["span_correct"] = bool(actual) and (
            evidence is None
            if key is None
            else evidence is not None
            and evidence["value"] == key["value"]
            and list(evidence["span"]) == list(key["span"])
        )
        r["content_correct"] = actual.get("label") == r["expected_utterance"]
        groups[r["condition"]].append(r)
    metrics = ["source_correct", "span_correct", "content_correct"] + (
        ["spoken_correct"] if speak else []
    )
    report = {}
    for cond, rows in groups.items():
        report[cond] = {
            "total": len(rows),
            **{k: sum(r[k] for r in rows) for k in metrics},
        }
    for k in metrics if args.panel == "interventions" else []:
        paired = {r["question"] for r in groups["current"] if r[k]} & {
            r["question"] for r in groups["revision"] if r[k]
        }
        report["both_versions_" + k] = len(paired)
    if args.panel == "weekdays":
        report.update(weekday_metrics(traces, metrics))
    write_json(
        out / "report.json",
        {
            "panel": args.panel,
            "split": args.split,
            "recordings": len(starts),
            "trials": len(traces),
            "weights": engine.checkpoints,
            "reader_query": engine.reader_query,
            "endpoint_grace_ticks": args.endpoint_grace_ticks,
            "speech_folder": folder,
            "scores": report,
        },
    )
    with (out / "traces.jsonl").open("w") as f:
        for r in traces:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


def weekday_metrics(traces, metrics):
    groups = defaultdict(list)
    for row in traces:
        key = row["expected"]
        groups[key["scope"], key["site"], key["field"], key["family"]].append(row)
    if not all(
        len({r["expected"]["day"] for r in rows}) == 5 for rows in groups.values()
    ):
        raise ValueError("Incomplete five-day group")
    correct_request = [
        row
        for row in traces
        if all(
            row["result"].get(key) == row["expected"][key]
            for key in ("site", "day", "field")
        )
    ]
    correct_route = [row for row in correct_request if row["source_correct"]]
    return {
        "handbooks": len({row["expected"]["scope"] for row in traces}),
        "five_day_groups": len(groups),
        "all_five_days": {
            metric: sum(all(row[metric] for row in group) for group in groups.values())
            for metric in metrics
        },
        "request_slots_correct": len(correct_request),
        "always_default_value_correct": sum(
            row["expected"]["evidence"]["value"] == row["expected"]["default_value"]
            for row in traces
        ),
        "exact_span_given_correct_request_and_source": {
            "correct": sum(row["span_correct"] for row in correct_route),
            "total": len(correct_route),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    add_model_arguments(p)
    p.add_argument("--split", choices=("development", "test"), default="development")
    p.add_argument(
        "--recordings",
        type=int,
        default=12,
        help="Intervention panel size. The weekday and passage-context panels have fixed cohorts.",
    )
    p.add_argument(
        "--panel",
        choices=(
            "interventions",
            "weekdays",
            "passage-context",
            "passage-status",
            "answerability",
            "wording-transfer",
            "wording-scale",
            "paraphrase-agreement",
            "local-rule-revision",
            "proposal-verification",
            "weekday-speakers",
            "weekday-fronted",
            "weekday-position",
            "field-pairs",
            "interleaved-rules",
            "support-deletion",
        ),
        default="interventions",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--endpoint-grace-ticks", type=int, default=0)
    p.add_argument("--speech-folder", choices=SPEECH_FOLDERS)
    evaluate(p.parse_args())
