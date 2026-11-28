import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from .callers import AcousticPolicy
from .hours_data import training, twins
from .hours_review import handbooks, score
from .session import Receptionist
from .voice_text import UNKNOWN


class HoursTests(unittest.TestCase):
    def test_optional_gate_preserves_original_logits(self):
        old = AcousticPolicy().eval()
        new = AcousticPolicy(hours=True).eval()
        missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
        self.assertTrue(missing and all(k.startswith("hours.") for k in missing))
        self.assertFalse(unexpected)
        x, n = torch.randn(2, 7, 1024), torch.tensor([5, 7])
        with torch.no_grad():
            a = old(x, n)
            for margin in (-2, 2):
                new.hours.classifier[-1].weight.zero_()
                new.hours.classifier[-1].bias.fill_(margin)
                loaded = AcousticPolicy.from_weights(new.state_dict()).eval()
                b = loaded(x, n)
                for orig, extended in zip(a, b, strict=True):
                    torch.testing.assert_close(orig, extended[:, : orig.size(1)])
                self.assertTrue(((b[2].argmax(1) == 3) == (margin > 0)).all())
        self.assertIsNone(AcousticPolicy.from_weights(old.state_dict()).hours)

    def test_combined_read_publishes_once_and_requires_both_times(self):
        engine = Receptionist.__new__(Receptionist)
        engine.device = "cpu"
        engine.reader_query = "top1"
        passage = SimpleNamespace(
            text="07:40 and 16:30", row=SimpleNamespace(title="Hours"), section="entry"
        )
        site = torch.tensor([[1.0, 0.0, 0.0]])
        day = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
        field = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        for second, expect in (
            ("16:30", "We open at seven forty a.m. We close at four thirty p.m."),
            (None, UNKNOWN),
            ("unavailable", UNKNOWN),
        ):
            engine.tools = Mock()
            engine.tools.lookup.return_value = passage, {"source": "s", "version": 2}
            engine.text = Mock()
            engine.text.encode.return_value = (
                torch.zeros((2, 8)),
                torch.tensor([0, 0]),
                [(0, 5), (10, 15)],
            )
            engine.reader = Mock()
            engine.reader.extract.side_effect = [
                {"value": "07:40", "span": [0, 5]},
                {"value": second, "span": [10, 15]} if second else None,
            ]
            utterance, trace = engine.ground(None, (site, day, field))
            self.assertEqual(utterance, expect)
            self.assertEqual(trace["source"], "s")
            self.assertEqual(trace["version"], 2)
            self.assertEqual(list(trace["field_evidence"]), ["opening", "closing"])
            engine.tools.lookup.assert_called_once()
            engine.text.encode.assert_called_once()
            engine.reader.publish.assert_called_once()
            self.assertEqual(
                [
                    c.args[2].argmax().item()
                    for c in engine.reader.extract.call_args_list
                ],
                [0, 1],
            )
            self.assertTrue(
                all(
                    c.args[0] is engine.reader.publish.return_value
                    for c in engine.reader.extract.call_args_list
                )
            )

    def test_soft_single_field_query_matches_parent_probabilities(self):
        engine = Receptionist.__new__(Receptionist)
        engine.device = "cpu"
        engine.reader_query = "soft"
        engine.tools = Mock()
        engine.tools.lookup.side_effect = lambda *_: (
            SimpleNamespace(
                text="07:40", row=SimpleNamespace(title="Office"), section="entry"
            ),
            {"source": "s", "version": 1},
        )
        engine.text = Mock()
        engine.text.encode.return_value = torch.zeros(1, 8), torch.zeros(1), [(0, 5)]
        engine.reader = Mock()
        engine.reader.extract.return_value = {"value": "07:40", "span": [0, 5]}
        site, day = torch.eye(3)[:1], torch.eye(5)[:1]
        original = torch.tensor([[0.7, 0.2, 0.1]])
        augmented = torch.cat([original * 0.9, torch.tensor([[0.1]])], dim=1)
        for field in (original, augmented):
            answer, trace = engine.ground(None, (site, day, field))
            self.assertEqual(answer, "We open at seven forty a.m.")
            self.assertEqual(trace["evidence"]["value"], "07:40")
            self.assertNotIn("field_evidence", trace)
            torch.testing.assert_close(
                engine.reader.extract.call_args.args[2][:, 0], original
            )

    def test_media_and_counterfactuals(self):
        fit = list(training())
        evaluation = list(twins())
        self.assertEqual((len(fit), len(evaluation)), (160, 36))
        self.assertTrue(
            {r["speaker"] for r in fit}.isdisjoint(r["speaker"] for r in evaluation)
        )
        self.assertTrue(
            {r["text"].lower() for r in fit}.isdisjoint(
                r["text"].lower() for r in evaluation
            )
        )
        for name, pack, gold in handbooks():
            if name == "empty":
                self.assertFalse(pack.docs)
                continue
            body = pack.docs[gold["source"]]["sections"]["entry"]
            for s in gold["spans"].values():
                if s:
                    self.assertEqual(body[slice(*s["span"])], s["value"])
            self.assertEqual(bool(gold["spans"]["closing"]), name != "partial")
        _, _, gold = next(handbooks())
        self.assertFalse(
            score("We open at seven forty p.m. We close at four thirty p.m.", [], gold)[
                "audible"
            ]
        )
        self.assertFalse(
            score("We close at four thirty p.m. We open at seven forty a.m.", [], gold)[
                "audible"
            ]
        )
        self.assertTrue(score(gold["text"], [], gold)["audible"])


if __name__ == "__main__":
    unittest.main()
