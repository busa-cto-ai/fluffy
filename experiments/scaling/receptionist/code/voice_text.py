"""Spell values copied from a document for the single English acoustic renderer."""

import re

from .corpus import FIELDS, inventory

DIGITS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
]
TEENS = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}
UNKNOWN = "I don't know."


def number(n):
    if n < 10:
        return DIGITS[n]
    if n < 20:
        return TEENS[n - 10]
    return TENS[n // 10] + (" " + DIGITS[n % 10] if n % 10 else "")


def reply(field, value):
    if value is None:
        return UNKNOWN
    if field == 2 and re.fullmatch(r"\d{3}", value):
        return "Please use room " + " ".join(DIGITS[int(c)] for c in value) + "."
    if field in (0, 1) and re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        h, m = map(int, value.split(":"))
        minutes = "" if not m else (" oh " if m < 10 else " ") + number(m)
        return (
            ("We open at " if field == 0 else "We close at ")
            + number(h % 12 or 12)
            + minutes
            + (" a.m." if h < 12 else " p.m.")
        )
    return UNKNOWN


def phrases(split):
    for field, name in enumerate(FIELDS):
        for val in inventory(split, name):
            yield reply(field, val)
    if split == "train":
        yield UNKNOWN
