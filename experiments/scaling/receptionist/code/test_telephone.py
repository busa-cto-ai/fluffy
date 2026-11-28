import json
import unittest

from .binding_human import books
from .hours_data import HUMAN
from .listener_review import read
from .telephone_data import INDEX, SOURCE, SPLITS, VOICES, normalize
from .telephone_eval import FRESH, SOCIAL
from .telephone_replay import joint


class TelephoneStudyTests(unittest.TestCase):
    def test_training_and_development_inputs_are_disjoint(self):
        splits = {}
        scripts = {}
        for part, name in SPLITS.items():
            rows = [
                json.loads(line)
                for line in (INDEX / (name + ".jsonl")).read_text().splitlines()
            ]
            self.assertEqual(
                {(r["language"], r["role"], r["split"]) for r in rows},
                {("en", "input", name)},
            )
            self.assertEqual(
                {r["voice"].split("/")[-1] for r in rows}, set(VOICES[part])
            )
            scripts[part] = {normalize(r["text"]) for r in rows}
            self.assertEqual(len(rows), 2 * len(scripts[part]))
            splits[part] = {
                r["conversation"] for r in read(SOURCE)["rows"] if r["split"] == part
            }
        self.assertTrue(splits["fit"].isdisjoint(splits["development"]))
        self.assertTrue(scripts["fit"].isdisjoint(scripts["development"]))
        self.assertTrue(set(VOICES["fit"]).isdisjoint(VOICES["development"]))

    def test_additional_callers_and_control_turns(self):
        old = {r["id"]: r for r in read(HUMAN)["rows"]}
        new = read(FRESH)["rows"]
        speakers = {r["speaker"] for r in new}
        primary = [r["speaker"] for r in new if r["primary"]]
        self.assertEqual(len(speakers), 6)
        self.assertEqual(sorted(primary), sorted(speakers))
        self.assertTrue(speakers.isdisjoint(r["speaker"] for r in old.values()))
        for r in read(SOCIAL)["rows"]:
            request = old[r["id"]]
            self.assertEqual(request["speaker"], r["speaker"])
            a, b = r["crop_ms"]
            c, d = request["crop_ms"]
            self.assertTrue(b <= c or a >= d)

    def test_source_revision_each_span_and_spoken_output_are_scored(self):
        for _, _, gold in books(0):
            e = {
                "kind": "grounded",
                "source": gold["source"],
                "version": gold["version"],
                "field_evidence": gold["spans"],
                "field": "hours",
                "label": gold["text"],
            }
            self.assertTrue(joint(gold["text"], [e], gold)["joint"])
            for events in (
                [],
                [e, e],
                [dict(e, version=999)],
                [dict(e, field_evidence={})],
            ):
                self.assertFalse(joint(gold["text"], events, gold)["joint"])
            self.assertFalse(joint("", [e], gold)["joint"])
