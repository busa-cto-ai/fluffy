"""Write small scripted duplex trajectories for verifying the remote pipeline."""

import argparse
import json
from pathlib import Path

import torch

from experiments.phase_b.owned_duplex.code.replay import wav
from experiments.phase_b.owned_duplex.code.train import utterance


def put(track, tick, text, voice):
    x = utterance(text, voice).flatten()
    track.flatten()[tick * 1920 : tick * 1920 + len(x)] = x
    return tick + (len(x) + 1919) // 1920


def schedule_lookup(events, actions, frames, t, epoch, code, rid, answer, arrival):
    source = "shipment_" + code
    actions.extend(
        [
            {"tick": t, "id": rid, "epoch": epoch, "op": "SEARCH", "argument": code},
            {
                "tick": t + 4,
                "id": rid + 1,
                "epoch": epoch,
                "op": "READ",
                "argument": code,
            },
        ]
    )

    def event(tick, kind, ident, **kw):
        events.append(dict(tick=tick, kind=kind, id=ident, epoch=epoch, **kw))

    event(t + 1, "issued", rid, op="SEARCH")
    event(t + 3, "hits", rid, hits={source: 1})
    event(t + 5, "issued", rid + 1, op="READ", source=source)
    if answer:
        event(
            arrival,
            "evidence",
            rid + 1,
            source=source,
            version=1,
            expires=frames + 5,
            text=f"Departure moved to {answer} UTC.",
        )
    else:
        event(arrival, "failure", rid + 1)


def fixture(out):
    rows = []
    for title, time, spoken in [
        ("original", "09:15", "nine fifteen"),
        ("swap", "09:45", "nine forty five"),
        ("withheld", None, None),
        ("repair", "14:15", "fourteen fifteen"),
    ]:
        frames = 88
        user = torch.zeros(frames, 1920, dtype=torch.int16)
        assistant = torch.zeros_like(user)
        intervals = []

        put(user, 1, "alpha", "alloy")
        events = []
        actions = []

        if title == "repair":
            schedule_lookup(events, actions, frames, 11, 0, "A148", 1, "09:15", 42)
            # An ungrounded acknowledgement overlaps the start of the correction.
            end = put(assistant, 21, "Let me check the schedule", "slt")
            cut = min(end, 24)
            last = int(assistant[cut - 1, -1])
            assistant[cut:] = 0
            assistant[cut, :120] = torch.linspace(last, 0, 120).short()
            intervals.append([21, cut])
            put(user, 24, "bravo", "alloy")
            events.append({"tick": 24, "kind": "revision", "epoch": 1})
            schedule_lookup(events, actions, frames, 35, 1, "A184", 3, time, 47)
            begin = 49
        else:
            schedule_lookup(events, actions, frames, 11, 0, "A148", 1, time, 22)
            begin = 24
        if spoken:
            end = put(assistant, begin, "It leaves at " + spoken, "slt")
            intervals.append([begin, end])
        rows.append(
            save_session(out, title, user, assistant, intervals, events, actions)
        )
    return rows


def save_session(out, title, user, assistant, intervals, events, actions):
    for name, track in (("user", user), ("assistant", assistant)):
        wav(out / f"{title}-{name}.wav", list(track))
    return {
        "session_id": title,
        "user_wav": f"{title}-user.wav",
        "assistant_wav": f"{title}-assistant.wav",
        "speech_intervals": intervals,
        "events": events,
        "actions": actions,
    }


def heldout(out):
    rows = []
    frames = 100
    lookup = "What is the departure time for shipment alpha?"
    for title, prompt, fact, reply in (
        ("early", lookup, "07:20", "The departure is at seven twenty."),
        ("late", lookup, "18:50", "The departure is at eighteen fifty."),
        ("unavailable", lookup, None, "I could not verify the time."),
        ("mention", "I wrote shipment alpha on a piece of paper.", None, "Okay."),
        ("decline", "Please do not look up shipment alpha.", None, "Okay."),
    ):
        user = torch.zeros(frames, 1920, dtype=torch.int16)
        assistant = torch.zeros_like(user)
        end = put(user, 1, prompt, "awb")
        events, actions = [], []
        if prompt == lookup:
            schedule_lookup(events, actions, frames, end, 0, "A148", 1, fact, end + 12)
            begin = end + 14
        else:
            begin = end + 2
        stop = put(assistant, begin, reply, "slt")
        rows.append(
            save_session(out, title, user, assistant, [[begin, stop]], events, actions)
        )
    return rows


def write(out, panel="fixture"):
    rows = heldout(out) if panel == "heldout" else fixture(out)
    (out / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--panel", choices=("fixture", "heldout"), default="fixture")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out, args.panel)
