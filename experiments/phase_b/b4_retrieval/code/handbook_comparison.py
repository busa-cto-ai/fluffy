"""Compare the frozen B4 and receptionist systems on identical guided microphone calls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from experiments.phase_b.b3_evidence.code.evaluate import sound, transcript_fact
from experiments.scaling.receptionist.code.bundle import COMPONENTS, load
from experiments.scaling.receptionist.code.corpus import ROOT
from experiments.scaling.receptionist.code.service_fusion_live import ARM, RUN
from experiments.scaling.receptionist.code.service_fusion_replay import load_engine
from experiments.scaling.receptionist.code.session import Session as ReceptionistSession
from src.admission import file_hash
from src.codec import FRAME
from src.model_store import MODELS

from .evaluate import QUESTIONS
from .runtime import catalog
from .session import Engine, Session

# Keep the historical comparison tied to its original microphone recordings.
GUIDED = Path(__file__).resolve().parents[1] / "data/guided"
COMPARISON_INPUTS = {
    "hours": ("What time does the office open?", GUIDED / "hours.wav"),
    "badge": ("Where do I go to collect my badge?", QUESTIONS["badge"][0]),
    "light": ("What color path should I follow?", GUIDED / "light.wav"),
}


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    if args.system == "b4":
        engine = Engine(args.device, model_dir=MODELS / "weights/b4-handbook-v1")
    elif args.system == "candidate-05":
        bundle = argparse.Namespace(
            device=args.device,
            model_dir=MODELS / "weights/receptionist-candidate-05",
            release="receptionist-candidate-05",
            reader_query=None,
            **dict.fromkeys(COMPONENTS),
        )
        engine, _ = load(bundle, require_voice=True)
    else:
        engine = load_engine(RUN, ARM, args.device)
        receipt = json.loads(
            (ROOT / f"results/service-fusion-replay-{ARM}.json").read_text()
        )
        if engine.checkpoints != receipt["weights"]:
            raise ValueError("Assistant differs from the live speech-37 checkpoints")
    transcribe = load_transcriber(Path("work/whisper-small.en"), args.device)
    quiet = np.zeros(FRAME, dtype="<i2")
    rows = []
    for topic, (question, path) in COMPARISON_INPUTS.items():
        _, _, source, _, original, updated = QUESTIONS[topic]
        mic = sound(path)
        for profile, expected in (
            ("standard", original),
            ("alternate", updated),
            ("empty", "unknown"),
        ):
            if args.system == "b4":
                session = Session(engine, profile)
            else:
                session = ReceptionistSession(
                    engine,
                    catalog(profile),
                    endpoint_grace_ticks=2 if args.system == "speech-37" else 0,
                )
            output, events = [], []
            try:
                for frame in [quiet] * 4 + list(mic) + [quiet] * 75:
                    _, pcm, tick_events = session.step(frame)
                    output.append(pcm)
                    events.extend(tick_events)
                    # Wait for worker computation between ticks. This compares
                    # content through the real session and makes no latency claim.
                    pending = (
                        session.tools.future if args.system == "b4" else session.pending
                    )
                    if pending is not None:
                        pending.result()
            finally:
                session.close()
            wav = args.out / f"{topic}-{profile}.wav"
            write_wav(wav, np.concatenate(output))
            heard = transcribe(wav)
            answers = [e for e in events if e["kind"] in ("grounded", "reply")]
            reads = (
                [e for e in events if e["kind"] == "accepted"]
                if args.system == "b4"
                else answers
            )
            bindings = [(e["source"], e["version"]) for e in reads if e.get("source")]
            expected_binding = (
                []
                if profile == "empty"
                else [(source, 2 if profile == "alternate" else 1)]
            )
            rows.append(
                {
                    "topic": topic,
                    "question": question,
                    "profile": profile,
                    "expected": expected,
                    "input_sha256": file_hash(path),
                    "wav": wav.name,
                    "transcript": heard,
                    "spoken": len(answers) == 1 and transcript_fact(heard) == expected,
                    "source_correct": bindings == expected_binding,
                    "events": events,
                }
            )
            print(topic, profile, expected, heard, flush=True)
    (args.out / "report.json").write_text(
        json.dumps(
            {"system": args.system, "checkpoints": engine.checkpoints, "trials": rows},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=("b4", "candidate-05", "speech-37"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
