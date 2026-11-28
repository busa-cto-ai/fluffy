"""Run the speech-conditioned receptionist and its revision controls on loopback."""

import argparse
import json
from html import escape
from pathlib import Path

import torch
from aiohttp import web

from experiments.phase_b.b2_duplex.code.voice_lab import render
from src.admission import file_hash
from src.model_store import verify_release

from .corpus import ROOT
from .reasoning_data import BASE
from .serve import serve_handbooks
from .service_fusion_replay import editions, load_engine

RUN = Path("runs/receptionist-service-fusion-01")
ARM = "speech-37"
LABELS = {
    "visits-first": "Original hours",
    "visits-second": "Swapped service hours",
    "phone-only": "Telephone only",
    "visits-restored": "Revised visitor hours",
    "new-minutes": "Revised phone minutes",
    "empty": "Empty handbook",
}


def app(run, traces, device):
    verify_release(BASE.name, BASE)
    engine = load_engine(run, ARM, device)
    receipt = json.loads(
        (ROOT / f"results/service-fusion-replay-{ARM}.json").read_text()
    )
    if engine.checkpoints != receipt["weights"] or engine.reader.head.mode != "speech":
        raise ValueError(
            "Live weights differ from the evaluated speech-conditioned assistant"
        )

    labeled = {
        name: (pack, source, version) for name, pack, source, version, _ in editions()
    }
    packs = {}
    options = []
    for name, label in LABELS.items():
        pack, source, version = labeled[name]
        packs[name] = pack
        body = pack.docs[source]["sections"]["entry"] if source else ""
        options.append(
            f'<option value="{escape(name)}" data-source="{escape(source or "")}" '
            f'data-version="{version or ""}" data-body="{escape(body)}">{escape(label)}</option>'
        )

    question = run / "replay" / ARM / "caller-kal-0-1.wav"
    paired = json.loads(
        (ROOT / "results/service-fusion-paired-replay.json").read_text()
    )
    sample_available = (
        question.is_file()
        and file_hash(question) == paired["first_phone_question"][0]["input"]
    )
    front = render(
        title="Receptionist",
        description="Ask about office hours. Change the handbook and ask again.",
        model=ARM,
        device=device,
        reader=engine.checkpoints["reader"],
        question="What time does the office open for phone calls on Monday?",
        input_help=(
            "Use your microphone or send this recorded question through the assistant."
            if sample_available
            else "Start the microphone and ask the question aloud."
        ),
        handbook="Office handbook",
        editions="".join(options),
        behavior=Path(__file__).with_suffix(".js"),
        sample_url="/question.wav" if sample_available else None,
    )
    application = serve_handbooks(engine, traces, packs, front, endpoint_grace_ticks=2)
    if sample_available:

        async def sample(_):
            return web.FileResponse(question, headers={"Content-Type": "audio/wav"})

        application.router.add_get("/question.wav", sample)
    return application


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--traces", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--port", type=int, default=9037)
    a = p.parse_args()
    torch.set_num_threads(2)
    web.run_app(
        app(a.run, a.traces or a.run / "live", a.device), host="127.0.0.1", port=a.port
    )
