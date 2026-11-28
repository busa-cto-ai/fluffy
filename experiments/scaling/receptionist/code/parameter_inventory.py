"""Count distinct neural components loaded by the receptionist and its joint-reader variant."""

import argparse
from pathlib import Path

from src.admission import file_hash

from .callers import AcousticPolicy
from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .session import Receptionist
from .telephone_eval import path_for
from .weekday_states import load


def count(model):
    return sum(p.numel() for p in model.parameters())


def inventory(run, fusion_run=None):
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        BASE / "reader.pt",
        BASE / "voice.pt",
        "cpu",
        assets=BASE,
    )
    common = {
        "Mimi": count(engine.input.model),
        "directory_BERT": count(engine.tools.encoder.bert),
        "passage_ModernBERT": count(engine.text.encoder),
        "retrieval": count(engine.tools.policy),
        "voice": count(engine.speaker.model),
    }
    if count(engine.speaker.codec.model) != common["Mimi"]:
        raise ValueError("Unexpected output codec")
    sets = {}
    readers = {
        name: run / name / "reader.pt"
        for name in ("pointer", "independent-37", "joint-37")
    }
    readers = {"candidate-05": BASE / "reader.pt", **readers}
    if fusion_run:
        readers["service-fusion-speech-37"] = fusion_run / "speech-37/reader.pt"
    for name, reader in readers.items():
        packaged = name == "candidate-05"
        listener = BASE / "listener.pt" if packaged else path_for(PARENT_RUN, "lexical")
        parts = common | {
            "listener": count(AcousticPolicy.from_weights(load(listener))),
            "reader": count(SpanPolicy.from_bundle(load(reader))),
        }
        sets[name] = {
            "components": parts,
            "total": sum(parts.values()),
            "listener_sha256": file_hash(listener),
            "reader_sha256": file_hash(reader),
            "locally_fitted_modules": sum(
                parts[k] for k in ("listener", "retrieval", "reader", "voice")
            ),
        }
    write_json(
        ROOT / "results/receptionist-parameter-inventory.json",
        {
            "models": sets,
            "counting": "Unique component weights, including each frozen backbone once. Input/output Mimi copies share checkpoint contents. Excludes teacher, evaluation ASR, and unused directory-passage projection. Locally fitted is cumulative across stages; each fit optimizes a subset.",
        },
    )
    print({k: r["total"] for k, r in sets.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--fusion-run", type=Path)
    args = p.parse_args()
    inventory(args.run, args.fusion_run)
