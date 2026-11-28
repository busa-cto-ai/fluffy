"""Derive matched telephone-channel views of training requests for the frozen speech listener."""

import argparse
import fcntl
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.admission import file_hash
from src.codec import MimiCodec

from .admission import verify_rows
from .corpus import ROOT, WORK, write_json
from .hours_fit import capture, telephone
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .telephone_data import INDEX, SPLITS, scripts
from .voice import CODEC, read_pcm
from .weekday_fit import parent_listener
from .weekday_states import load


def resample(pcm, source_rate, target_rate):
    data = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(source_rate),
            "-i",
            "pipe:0",
            "-ar",
            str(target_rate),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=pcm.tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(data, dtype="<i2")


def channel(pcm, identity, view):
    """Apply stable speed, gain, noise and 8-bit mu-law quantization after band limiting."""
    seed = int.from_bytes(
        hashlib.sha256(f"phone-v1/{identity}/{view}".encode()).digest()[:8], "big"
    )
    rng = np.random.default_rng(seed)
    # Two independently varied sides of the original recording's speaking rate.
    rate = int(rng.integers(86, 99) if view == 0 else rng.integers(102, 117))
    gain = float(rng.uniform(-10, 3))
    snr = float(rng.uniform(19, 35))
    native = resample(pcm, 240 * rate, 8000).astype(np.float64) / 32768
    active = native[np.abs(native) > 0.01]
    if not len(active):
        raise ValueError("Training view is silent")
    sigma = np.sqrt(np.mean(active**2)) * 10 ** (-snr / 20)
    x = (native + rng.normal(0, sigma, len(native))) * 10 ** (gain / 20)
    x = np.clip(x, -1, 1)
    code = np.sign(x) * np.log1p(255 * np.abs(x)) / np.log(256)
    code = np.rint((code + 1) * 127.5) / 127.5 - 1
    signal = np.sign(code) * np.expm1(np.abs(code) * np.log(256)) / 255
    audio = resample(np.rint(signal * 32767).astype("<i2"), 8000, 24000)
    return audio, {"speed": rate / 100, "gain_db": gain, "snr_db": snr}


def prepare(run, device):
    split = SPLITS["fit"]
    root = WORK / "callers" / split
    rows = read(root / "manifest.json")
    verify_rows(split, "input", rows)
    if [
        {k: r[k] for k in s} for r, s in zip(rows, scripts("fit"), strict=True)
    ] != list(scripts("fit")):
        raise ValueError("Different training inventory")
    prov = {
        k: file_hash(p)
        for k, p in {
            "training": INDEX / (split + ".jsonl"),
            "codec": CODEC,
            "listener": BASE / "listener.pt",
            "view": Path(__file__),
            "endpoint": ROOT / "code/hours_fit.py",
            "session": ROOT / "code/session.py",
        }.items()
    }
    dest = run / "views.pt"
    if dest.exists():
        if load(dest)["provenance"] != prov:
            raise ValueError("Training views have different inputs")
        return
    engine = SimpleNamespace(
        device=device,
        listener=parent_listener().to(device),
        input=MimiCodec(device, weights=CODEC),
    )
    bank = {"rows": [], "states": [], "excluded": [], "provenance": prov}
    evidence = []
    for row in rows:
        narrow = telephone(read_pcm(root / row["wav"]))
        for view in range(2):
            audio, params = channel(narrow, row["id"], view)
            states = capture(engine, audio, 2)
            meta = {
                "id": row["id"],
                "view": view,
                "field": row["field"],
                "split": split,
                "wav_sha256": row["sha256"],
                "pcm_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
                "endpoints": len(states),
                **params,
            }
            evidence.append(meta)
            if len(states) == 1:
                bank["rows"].append(meta)
                bank["states"].append(states[0])
            else:
                bank["excluded"].append(meta)
    atomic_save(bank, dest)
    write_json(
        ROOT / "results/telephone-views-data.json",
        {"provenance": prov, "bank": file_hash(dest), "rows": evidence},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "views.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
