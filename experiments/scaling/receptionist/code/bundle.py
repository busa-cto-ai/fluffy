"""Load the same inspected receptionist weights for evaluation and microphone serving."""

import json
from pathlib import Path

from src.model_store import MODELS, verify_release

from .session import Receptionist

CANDIDATE = "receptionist-candidate-01"
RELEASES = tuple(sorted(p.stem for p in MODELS.glob("receptionist-candidate-*.json")))
COMPONENTS = ("listener", "retrieval", "reader", "voice")


def add_model_arguments(parser):
    parser.add_argument(
        "--completion",
        type=Path,
        help="Optional trained turn-completion gate matched to the listener.",
    )
    parser.add_argument(
        "--model-dir", type=Path, help="Verified receptionist candidate bundle."
    )
    parser.add_argument(
        "--release", choices=RELEASES, help="Manifest for a renamed bundle directory."
    )
    for name in COMPONENTS:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--reader-query", choices=("soft", "top1"))


def load(args, *, require_voice=False):
    directory = args.model_dir
    weights = {name: getattr(args, name) for name in COMPONENTS}
    if directory is not None:
        if any(weights.values()) or args.reader_query is not None:
            raise ValueError(
                "Use the bundle's frozen components and reader query with --model-dir"
            )
        release = args.release or (
            directory.name if directory.name in RELEASES else CANDIDATE
        )
        verify_release(release, directory)
        recipe = json.loads((MODELS / (release + ".json")).read_text())
        weights = {name: directory / (name + ".pt") for name in COMPONENTS}
        mode = recipe["reader_query"]
        references = recipe["acoustic_corpus"]
    else:
        if args.release:
            raise ValueError("--release requires --model-dir")
        for name, path in weights.items():
            if path is None and (name != "voice" or require_voice):
                raise ValueError(f"Provide --{name} or --model-dir")
        mode = args.reader_query or "soft"
        references = "speech"
    return Receptionist(
        **weights,
        device=args.device,
        reader_query=mode,
        assets=directory,
        completion=getattr(args, "completion", None),
    ), references
