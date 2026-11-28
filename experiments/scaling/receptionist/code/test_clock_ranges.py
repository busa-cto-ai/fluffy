import unittest

import torch
from torch import nn

from .range_data import example
from .range_panels import availability_panel, panels
from .range_reader import CLOCK, ClockRangeReader, clock_value, features
from .range_scope import support_examples


class EchoParent(nn.Module):
    def publish(self, x, g):
        return (x, g)

    def extract(self, bank, day, field, body, offsets):
        return "fallback"


class RangeTests(unittest.TestCase):
    def test_support_edits_preserve_the_unaffected_day(self):
        for i in range(35):
            (before, a), (after, b) = support_examples("development", i)
            self.assertNotEqual(before, after)
            self.assertTrue(
                any(
                    p is not None and q is not None and p["value"] == q["value"]
                    for p, q in zip(a, b, strict=True)
                )
            )
            for body, gold in ((before, a), (after, b)):
                for span in filter(None, gold):
                    self.assertEqual(body[slice(*span["span"])], span["value"])

    def test_availability_panel_keeps_clock_distractors(self):
        rows = [r for r, _ in availability_panel()]
        self.assertEqual(len({r["document"] for r in rows}), 5)
        self.assertEqual(sum(r["span"] is not None for r in rows), 5)
        self.assertTrue(all(list(CLOCK.finditer(r["body"])) for r in rows))

    def test_clock_surfaces_and_boundaries(self):
        for raw, expected in [
            ("Midday", "12:00"),
            ("midnight", "00:00"),
            ("12am", "00:00"),
            ("12pm", "12:00"),
            ("9.05pm", "21:05"),
            ("8:30 a.m.", "08:30"),
            ("05:50", "05:50"),
        ]:
            self.assertEqual(clock_value(raw), expected)
        for raw in ("2026", "4", "25:00", "at 12pm", "9am to 6pm", "route7pm", ""):
            self.assertIsNone(clock_value(raw))
        text = "9am–5pm. 8 a.m. to 6 p.m."
        self.assertEqual(
            [m.group() for m in CLOCK.finditer(text)],
            ["9am", "5pm", "8 a.m.", "6 p.m."],
        )

    def test_repeated_times_keep_their_offsets_and_weekday_context(self):
        body = "Friday 9am–5pm\nMonday 9am–5pm"
        off = [(i, i + 1) for i, c in enumerate(body) if not c.isspace()]
        vectors, spans = features(body, off, torch.ones(len(off), 4))
        self.assertEqual(vectors.shape, (4, 28))
        self.assertNotEqual(spans[0]["span"], spans[2]["span"])
        self.assertEqual(vectors[0, -12:-7].tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(vectors[2, -12:-7].tolist(), [1, 0, 0, 0, 0])
        for span in spans:
            self.assertEqual(body[slice(*span["span"])], span["value"])

    def test_room_fallback_closed_and_separate_revision_banks(self):
        reader = ClockRangeReader(EchoParent(), 5)
        with torch.no_grad():
            reader.ranges.gate.weight.zero_()
            reader.ranges.gate.bias.fill_(1)
            for p in reader.ranges.score.parameters():
                p.zero_()
            reader.ranges.score[-1].bias.fill_(2)
        day = torch.eye(5)[0:1, None]
        fields = torch.eye(3)[:, None, None]
        for text, expected in [
            ("Monday closed", None),
            ("Monday 8am", "8am"),
            ("Monday 11am", "11am"),
        ]:
            off = [(i, i + 1) for i in range(len(text))]
            bank = reader.publish(
                torch.ones(1, len(off), 5), torch.zeros(1, len(off), dtype=torch.long)
            )
            for f in fields[:2]:
                out = reader.extract(bank, day, f, text, off)
                self.assertEqual(out["value"] if out else None, expected)
            self.assertEqual(
                reader.extract(bank, day, fields[2], text, off), "fallback"
            )

    def test_source_labels_and_counterfactual_revisions(self):
        edits = {}
        for r, p in panels():
            if r["view"] in ("confirmation", "revised"):
                self.assertEqual(p.docs[r["source"]]["sections"]["entry"], r["body"])
                if r["span"]:
                    self.assertEqual(
                        r["body"][slice(*r["span"]["span"])], r["span"]["value"]
                    )
                key = r["document"], r["day"], r["field"]
                edits.setdefault(key, {})[r["view"]] = r
        changes = 0
        for versions in edits.values():
            if "revised" in versions:
                a, b = versions["confirmation"], versions["revised"]
                self.assertEqual(a["source"], b["source"])
                self.assertNotEqual(a["version"], b["version"])
                changes += a["value"] != b["value"]
        self.assertEqual(changes, 6)

    def test_generated_labels_are_exact_and_disjoint_by_partition(self):
        hashes = set()
        for split in ("train", "development"):
            for i in range(80):
                r = example(split, i)
                if split == "development":
                    self.assertNotIn(r["body"], hashes)
                else:
                    hashes.add(r["body"])
                for s in filter(None, r["gold"]):
                    self.assertEqual(r["body"][slice(*s["span"])], s["value"])
                    self.assertIsNotNone(clock_value(s["value"]))
