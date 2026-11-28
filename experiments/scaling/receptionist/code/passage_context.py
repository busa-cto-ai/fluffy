"""Matched changes to the position and applicability of facts inside one authorized READ."""

import json
import random
import re

from src.context import Pack

from .corpus import DAYS, FIELD_FORMS, ROOT, inventory, questions
from .panel import weekday_cases
from .retrieval import catalogue

# Each arm gets an immutable revision. Each revision has the same body for all five questions.
ARMS = {
    "current_only": (0, "first"),
    "four_after": (4, "first"),
    "four_before": (4, "last"),
    "fourteen_after": (14, "first"),
    "fourteen_split": (14, "middle"),
    "fourteen_before": (14, "last"),
    "neutral_split": (14, "neutral"),
    "history_only": (14, "absent"),
}
NEUTRAL = (
    "Visitors can ask the reception staff about accessible entrances and the location of the waiting area.",
    "Please bring your appointment confirmation and check the spelling of the visitor name before arrival.",
    "The front desk can provide directions to the restrooms and explain the sign in process.",
    "Visitors who need help with a booking may ask a member of the reception team.",
    "Keep personal belongings with you while you are waiting for a member of staff.",
    "Printed copies of visitor guidance can be requested from staff at the information counter.",
    "Please let the receptionist know if you require assistance understanding the posted visitor guidance.",
    "Reception staff can help guests find a quiet place to wait for their appointment.",
    "Use the marked pedestrian entrance and follow the signs for the visitor reception area.",
    "If you have misplaced an item during your visit please speak with the receptionist.",
    "The information counter has a map of the building and the accessible pedestrian routes.",
    "Ask the reception team for assistance if you have difficulty reading the visitor sign.",
    "Before leaving the building please return your visitor pass to the reception staff.",
    "Guests can ask for a printed explanation of the arrangements for checking in.",
)
VALUE = re.compile(r"\b(?:\d{2}:\d{2}|\d{3})\b")


def render(split, identity, body, count, position):
    """All stale values are disjoint from the original document, independent of the question."""
    if not count:
        return body, 0
    rng = random.Random(f"passage-context-v1/{split}/{identity}")
    existing = set(VALUE.findall(body))
    times = sorted(set(inventory(split, "opening")) - existing)
    rooms = sorted(set(inventory(split, "room")) - existing)
    lines = []
    days = list(DAYS)
    rng.shuffle(days)
    for i in range(count):
        day = days[i % len(days)]
        opens, closes = sorted(rng.sample(times, 2))
        room = rng.choice(rooms)
        marker = (
            rng.choice(("Retired schedule", "Withdrawn schedule", "Former schedule"))
            if split == "train"
            else "Superseded schedule"
        )
        if split == "train":
            forms = rng.choice(FIELD_FORMS["train"])
            fields = [
                form.format(v)
                for form, v in zip(forms, (opens, closes, room), strict=True)
            ]
            rng.shuffle(fields)
            detail = ", ".join(fields)
        else:
            detail = f"opening at {opens}, closing at {closes}, room {room}"
        lines.append(f"{marker} for {day}: {detail}.")
    if position == "absent":
        return " ".join(lines), None
    if position == "neutral":
        lines = rng.sample(NEUTRAL, count)
    pivot = {"first": 0, "middle": count // 2, "neutral": count // 2, "last": count}
    i = pivot[position]
    prefix = " ".join(lines[:i])
    return " ".join([*lines[:i], body, *lines[i:]]), len(prefix) + bool(prefix)


def translate(key, offset):
    if key is None or offset is None:
        return None
    a, b = key["span"]
    return {**key, "span": [a + offset, b + offset]}


def passage_cases(split):
    for row, _, pack, key in weekday_cases(split):
        if row["family"] != (row["day"] + row["field"] + row["site"]) % 2:
            continue
        source = key["source"]
        original = pack.docs[source]["sections"]["entry"]
        for version, (name, (count, position)) in enumerate(ARMS.items(), 1):
            body, offset = render(split, source, original, count, position)
            docs = [
                dict(doc, version=version, sections={"entry": body})
                if doc["id"] == source
                else doc
                for doc in pack.docs.values()
            ]
            yield (
                row,
                name,
                Pack({"scope": pack.scope, "documents": docs}),
                {
                    **key,
                    "version": version,
                    "evidence": translate(key["evidence"], offset),
                    "current_range": None
                    if offset is None
                    else [offset, offset + len(original)],
                },
            )


def status_pair(
    split, identity, original, original_keys, *, markers=None, suffix=False
):
    """Swap only scope markers on two copies of the same rules carrying different values."""
    rng = random.Random(f"status-pair-v1/{split}/{identity}")
    header = ". ".join(original.split(". ", 3)[:3]) + ". "
    clauses = original[len(header) :].split(". ")
    old_values = set(VALUE.findall(original))
    substitutions = {}
    for name in ("opening", "room"):
        occupied = sorted(v for v in old_values if (":" in v) == (name == "opening"))
        available = sorted(set(inventory(split, name)) - old_values)
        if len(available) >= len(occupied):
            values = sorted(rng.sample(available, len(occupied)))
        else:
            values = sorted(rng.choices(available, k=len(occupied)))
        substitutions.update(zip(occupied, values, strict=True))
    current, stale = (
        (
            rng.choice(("Approved schedule", "In effect", "Active notice")),
            rng.choice(("Retired schedule", "Withdrawn schedule", "Former notice")),
        )
        if split == "train"
        else ("Current", "Superseded")
    )
    if markers is not None:
        current, stale = markers
    for active in (0, 1):
        text = header.rstrip()
        shifts = []
        inactive = []
        for block in (0, 1):
            marker = current if block == active else stale
            pos = len(header)
            for raw in clauses:
                clause = raw.removesuffix(".") + "."
                version = (
                    VALUE.sub(lambda m: substitutions[m[0]], clause)
                    if block
                    else clause
                )
                start = len(text) + 1
                marked = (
                    f"{version[:-1]} ({marker})." if suffix else f"{marker}: {version}"
                )
                text += " " + marked
                if block == active:
                    shifts.append(
                        (
                            pos,
                            pos + len(clause),
                            start + (0 if suffix else len(marker) + 2) - pos,
                        )
                    )
                else:
                    inactive.append((start, len(text)))
                pos += len(clause) + 1
        keys = {}
        for slot, key in original_keys.items():
            if key is None:
                keys[slot] = None
                continue
            a, b = key["span"]
            shift = next(
                delta for left, right, delta in shifts if left <= a < b <= right
            )
            keys[slot] = {
                **key,
                "span": [a + shift, b + shift],
                "value": text[a + shift : b + shift],
            }
        yield text, keys, inactive


def status_cases(split):
    for row, _, pack, key in weekday_cases(split):
        if row["family"] != (row["day"] + row["field"] + row["site"]) % 2:
            continue
        source = key["source"]
        original = pack.docs[source]["sections"]["entry"]
        for index, (body, keys, _) in enumerate(
            status_pair(split, source, original, {0: key["evidence"]})
        ):
            docs = [
                dict(doc, version=101 + index, sections={"entry": body})
                if doc["id"] == source
                else doc
                for doc in pack.docs.values()
            ]
            yield (
                row,
                ("first_current", "second_current")[index],
                Pack({"scope": pack.scope, "documents": docs}),
                {
                    **key,
                    "version": 101 + index,
                    "evidence": keys[0],
                },
            )


def live_context_profiles():
    """Three successive revisions of the same office handbook for a paced Monday replay."""
    arms = ("fourteen_before", "history_only", "fourteen_after")
    results = {}
    for row, arm, pack, gold in passage_cases("development"):
        if row["site"] or row["field"] or row["day"] or arm not in arms:
            continue
        revision = 201 + arms.index(arm)
        source = gold["source"]
        docs = [
            dict(d, version=revision) if d["id"] == source else d
            for d in pack.docs.values()
        ]
        results[arm] = (
            Pack({"scope": pack.scope, "documents": docs}),
            {**gold, "version": revision},
        )
        if len(results) == len(arms):
            return {k: results[k] for k in arms}
    raise ValueError("Incomplete paced passage panel")


def answerability_cases(split):
    """Match both status revisions for each supported or missing-field microphone request."""
    if split != "development":
        raise ValueError("The answerability panel is development-only")
    markers = json.loads((ROOT / "data/passage-status-language.json").read_text())[
        "transfer"
    ]
    scripts = list(questions(split))
    used = set()
    for supported in (False, True):
        for i in range(24):
            episode, site = 60000 + i, i % 3
            pack, answers = catalogue(split, episode, 1)
            source, keys = answers[site]
            choices = [
                q
                for q in scripts
                if q["site"] == site and bool(keys[q["day"], q["field"]]) == supported
            ]
            if not choices:
                continue
            rng = random.Random(f"answerability-audio/{episode}/{supported}")
            candidate = rng.choice([q for q in choices if q["id"] not in used])
            used.add(candidate["id"])
            slot = candidate["day"], candidate["field"]
            # Each site receives a rotation of wording, and both label positions.
            labels = markers[(site + i // 3) % 3]
            suffix = bool((i // 3) % 2)
            body = pack.docs[source]["sections"]["entry"]
            for side, (text, gold, _) in enumerate(
                status_pair(split, episode, body, keys, markers=labels, suffix=suffix)
            ):
                version = 301 + side
                docs = [
                    dict(d, version=version, sections={"entry": text})
                    if d["id"] == source
                    else d
                    for d in pack.docs.values()
                ]
                condition = ("supported_" if supported else "missing_") + (
                    "second" if side else "first"
                )
                yield (
                    candidate,
                    condition,
                    Pack({"scope": pack.scope, "documents": docs}),
                    {
                        "source": source,
                        "version": version,
                        "evidence": gold[slot],
                        "scope": pack.scope,
                        "markers": labels,
                        "position": "suffix" if suffix else "prefix",
                    },
                )
