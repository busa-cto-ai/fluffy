"""Fixed synthetic speech split for the cross-voice follow-up."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT / "data/voices.json").read_text())


def prompts(confirm=False):
    if confirm:
        for i, word in enumerate(("alpha", "bravo"), 1):
            for group, wanted in (
                ("confirmation_requests", 1),
                ("confirmation_mentions", 0),
            ):
                for j, template in enumerate(SPLIT[group]):
                    yield f"{group}-{j}-{word}", template.format(word), wanted, i
        return
    for group, wanted in (("request_prefix", 1), ("mention_prefix", 0), ("other", 0)):
        for j, text in enumerate(SPLIT[group]):
            yield f"{group}-{j}", text, wanted, 0
    yield "shared", SPLIT["shared"], 0, 0
    for i, word in enumerate(("alpha", "bravo"), 1):
        for group, wanted in (("requests", 1), ("mentions", 0)):
            for j, template in enumerate(SPLIT[group]):
                yield f"{group}-{j}-{word}", template.format(word), wanted, i


def frames(voice, key):
    import wave

    import numpy as np
    import torch

    from experiments.phase_b.owned_duplex.code.model import FRAME, RATE

    with wave.open(str(ROOT / "data/voices" / voice / f"{key}.wav")) as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError("Expected mono PCM16 at 24 kHz")
        x = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    active = np.flatnonzero(np.abs(x.astype(np.int32)) > 100)
    x = x[max(0, active[0] - 160) : active[-1] + 161]
    return torch.from_numpy(np.pad(x, (0, -len(x) % FRAME)).copy()).view(-1, FRAME)


if __name__ == "__main__":
    from openai import OpenAI

    from experiments.phase_b.owned_duplex.code.make_voices import render

    client = OpenAI(timeout=30, max_retries=1)
    for voice in SPLIT["train"] + [SPLIT["confirmation_voice"]]:
        for key, text, _, _ in prompts(voice == SPLIT["confirmation_voice"]):
            render(client, ROOT / "data/voices" / voice / f"{key}.wav", voice, text)
