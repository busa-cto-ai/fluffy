import unittest
from itertools import islice

import torch

from .evidence import SpanPolicy
from .fact_rank_data import passages
from .fact_ranker import FactRanker
from .response_support import decision_masks, loss, response_scores
from .rule_reader import RuleReader
from .support_audio import cases as deletion_calls
from .support_deletion import triplets
from .support_ranker import SupportRanker


class FactRankingTest(unittest.TestCase):
    def test_local_revision_maps_values_back_to_the_correct_physical_sentences(self):
        from .corpus import schedule
        from .fact_rank_data import interleave
        from .local_revision import compose
        from .passage_context import status_pair

        ep = 349003
        body, gold = schedule("development", ep, 1, 0)
        variants = list(
            status_pair(
                "development",
                ep,
                body,
                gold,
                markers=("This rule applies", "Withdrawn"),
            )
        )
        n = len(variants[0][2])
        for edition in (0, 1):
            self.assertEqual(
                compose(ep, variants, [edition] * n), interleave(ep, *variants[edition])
            )
        first, second = [0] * n, [0] * n
        second[0] = 1
        old, new = [compose(ep, variants, choices) for choices in (first, second)]
        values = lambda keys: {k: v["value"] for k, v in keys.items() if v}
        a, b = values(old[1]), values(new[1])
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(any(a[k] != b[k] for k in a))
        self.assertTrue(any(a[k] == b[k] for k in a))
        for value in new[1].values():
            if value:
                self.assertEqual(new[0][slice(*value["span"])], value["value"])

    @torch.inference_mode()
    def test_edition_margin_retains_null_and_span_heads_on_normal_bundle_path(self):
        from .edition_margin import EditionMarginRanker

        original = FactRanker(12).eval()
        w = torch.arange(12, dtype=torch.float32)[None]
        bundle = {
            "fact_ranker": True,
            "inputs": 12,
            "weights": {**original.state_dict(), "edition_direction.weight": w},
            "edition_margin_scale": 0,
        }
        model = SpanPolicy.from_bundle(bundle).eval()
        x = torch.randn(1, 8, 12)
        groups = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]])
        day, field = torch.eye(5)[None, :1], torch.eye(3)[None, 1:2]
        raw = original(original.publish(x, groups), day, field)
        bank = model.publish(x, groups)
        for got, want in zip(model(bank, day, field), raw, strict=True):
            torch.testing.assert_close(got, want, atol=0, rtol=0)
        model.scale_margin = 8
        scores, start, end = model(bank, day, field)
        torch.testing.assert_close(start, raw[1])
        torch.testing.assert_close(end, raw[2])
        torch.testing.assert_close(scores.amax(-1), raw[0].amax(-1))
        self.assertTrue(torch.equal(scores.argmax(-1) == 0, raw[0].argmax(-1) == 0))
        self.assertIsInstance(model, EditionMarginRanker)

    def test_paraphrase_agreement_pairs_the_same_edition_and_ignores_missing_slots(
        self,
    ):
        from .paraphrase_fit import symmetric_kl

        # Within one wording, the revision must change which of the two sentences wins.
        wording = torch.tensor([[[5.0, 0.0], [0.0, 5.0]], [[0.0, 5.0], [5.0, 0.0]]])
        logits = wording.repeat(2, 1, 1)
        labels = torch.tensor([[0, -1], [1, -1]]).repeat(2, 1)
        logits[2:, 1] *= -1
        self.assertAlmostEqual(float(symmetric_kl(logits, labels, 2.0)), 0.0)
        logits[2:, 0] = logits[:2, 0].flip(0)
        logits.requires_grad_()
        loss = symmetric_kl(logits, labels, 2.0)
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(logits.grad[:, 0].abs().any())
        self.assertFalse(logits.grad[:, 1].abs().any())

    def test_changing_edition_wording_keeps_the_handbook_and_gold_values_paired(self):
        from .listener_review import read
        from .wording_scale_data import DESIGN, passages
        from .wording_scale_review import shape

        markers = read(DESIGN)["training_markers"]
        narrow = list(islice(passages("fit", "narrow"), 48))
        varied = list(islice(passages("fit", "varied"), 48))
        self.assertEqual(len({case[2] for case in narrow}), 4)
        self.assertEqual(len({case[2] for case in varied}), 24)
        for old, new in zip(narrow, varied, strict=True):
            self.assertEqual(old[:2], new[:2])
            self.assertEqual(shape(old, markers), shape(new, markers))

    @torch.inference_mode()
    def test_late_filter_preserves_null_and_token_logits(self):
        model = FactRanker(12).eval()
        bundle = {
            "inputs": 12,
            "fact_ranker": True,
            "edition_threshold": 0.0,
            "weights": model.state_dict(),
        }
        reader = SpanPolicy.from_bundle(bundle).eval()
        vectors = torch.randn(1, 6, 12)
        groups = torch.tensor([[0, 0, 1, 1, 2, 2]])
        bank = reader.publish(vectors, groups)
        bank[0][0, 1:, -1] = torch.tensor([1.0, -1.0, 0.0])
        day, field = torch.eye(5)[:1, None], torch.eye(3)[:1, None]
        expected, left, right = model(bank, day, field)
        actual, a, b = reader(bank, day, field)
        self.assertTrue(torch.isneginf(actual[0, 0, 1]))
        torch.testing.assert_close(actual[:, :, [0, 2, 3]], expected[:, :, [0, 2, 3]])
        torch.testing.assert_close(a, left)
        torch.testing.assert_close(b, right)
        bank[0][0, 1:, -1] = 5.0
        self.assertIsNone(
            reader.extract(bank, day, field, "abcdef", [(i, i + 1) for i in range(6)])
        )

    def test_support_loss_ignores_a_proposal_already_rejected_by_the_response_path(
        self,
    ):
        def example(deletion):
            return {
                "field": 2,
                "arms": {
                    "intact": {"chosen_text": "386", "exact": True},
                    "requested_deleted": {"chosen_text": deletion, "exact": False},
                    "other_deleted": {"chosen_text": "386", "exact": True},
                },
            }

        correct, valid = decision_masks([example("07:00"), example("539")])
        scores = torch.ones(2, 3, requires_grad=True)
        loss(scores, torch.zeros_like(scores), correct, valid).backward()
        self.assertEqual(float(scores.grad[0, 1]), 0)
        self.assertGreater(float(scores.grad[1, 1]), 0)
        self.assertTrue((scores.grad[:, [0, 2]] < 0).all())
        observed = response_scores(scores.detach(), correct, valid)
        self.assertEqual(
            (
                observed["complete_triplets"],
                observed["missing_abstentions"],
                observed["missing_nulls"],
            ),
            (1, 1, 0),
        )

    def test_deletion_replay_holds_the_recording_and_source_identity_fixed(self):
        from collections import Counter

        rows = list(deletion_calls("development"))
        self.assertEqual(len(rows), 72)
        self.assertEqual(
            Counter(q["field"] for q, k, *_ in rows if k == "intact"),
            {0: 8, 1: 8, 2: 8},
        )
        for p in range(0, len(rows), 3):
            group = rows[p : p + 3]
            self.assertEqual(len({r[0]["id"] for r in group}), 1)
            self.assertEqual(
                len({(r[3]["source"], r[3]["version"], r[3]["scope"]) for r in group}),
                1,
            )
            self.assertEqual(
                [r[3]["evidence"] is None for r in group], [False, True, False]
            )
            self.assertEqual(
                group[0][3]["evidence"]["value"], group[2][3]["evidence"]["value"]
            )

    def test_support_training_changes_only_the_null_and_round_trips(self):
        torch.manual_seed(17)
        baseline = FactRanker(8).eval()
        model = SupportRanker(8).eval()
        missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all(k.startswith("support.") for k in missing))
        x = torch.rand(1, 12, 8)
        g = torch.tensor([[0] * 4 + [1] * 4 + [2] * 4])
        day = torch.eye(5)[:3][None]
        field = torch.eye(3)[None]
        with torch.no_grad():
            prior = baseline(baseline.publish(x, g), day, field)
            model.support[-1].bias.fill_(1.5)
            exported = SpanPolicy.from_bundle(
                {
                    "inputs": 8,
                    "weights": model.state_dict(),
                    "fact_ranker": True,
                    "support_ranker": True,
                }
            ).eval()
            after = exported(exported.publish(x, g), day, field)
        torch.testing.assert_close(after[0][:, :, :1], prior[0][:, :, :1] - 1.5)
        for a, b in zip(
            (after[0][:, :, 1:], *after[1:]),
            (prior[0][:, :, 1:], *prior[1:]),
            strict=True,
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_requested_and_control_deletions_keep_the_other_evidence_intact(self):
        seen = set()
        for part in ("calibration", "fresh"):
            rows = list(triplets(part))
            self.assertEqual(len(rows), 48 if part == "calibration" else 96)
            for r in rows:
                self.assertNotIn(r["episode"], seen)
                seen.add(r["episode"])
                (_, original, span), (_, missing, absent), (_, control, surviving) = r[
                    "arms"
                ]
                self.assertIn("an omitted detail for that day is unspecified", original)
                self.assertIsNone(absent)
                self.assertEqual(original[slice(*span)], control[slice(*surviving)])
                for text in (control, missing):
                    # Reinsert one contiguous substring to get the original document.
                    first = next(
                        i for i, (a, b) in enumerate(zip(original, text)) if a != b
                    )
                    delta = len(original) - len(text)
                    self.assertGreater(delta, 0)
                    self.assertEqual(original[:first] + original[first + delta :], text)

    def test_reordering_keeps_values_and_reverses_status_on_the_same_physical_rules(
        self,
    ):
        block = passages("fresh", "block")
        mixed = passages("fresh", "interleaved")
        for original, reordered in zip(block, mixed, strict=True):
            self.assertEqual(original[:4], reordered[:4])
            self.assertNotEqual(original[4], reordered[4])
            active = sorted(
                (k, v["value"] if v else None) for k, v in original[5].items()
            )
            self.assertEqual(
                active,
                sorted((k, v["value"] if v else None) for k, v in reordered[5].items()),
            )
            for v in filter(None, reordered[5].values()):
                a, b = v["span"]
                self.assertEqual(reordered[4][a:b], v["value"])
                self.assertFalse(any(start <= a < end for start, end in reordered[6]))
            self.assertEqual(
                sorted(original[4][a:b] for a, b in original[6]),
                sorted(reordered[4][a:b] for a, b in reordered[6]),
            )

    def test_rerank_changes_the_fact_and_preserves_null_margin_and_padding(self):
        head = FactRanker(8, width=8)
        # Inject known corrections for one request to exercise large score changes.
        head.rank_facts = torch.nn.Identity()
        base = torch.tensor([[[3.0, 4.0, 0.0, -1e4]], [[4.0, 4.0, 0.0, -1e4]]])
        features = torch.tensor([[[0.0], [100.0], [999.0]]]).expand(2, -1, -1)
        valid = torch.tensor([[True, True, False]]).expand(2, -1)
        joint = torch.ones(2, 1, 1)
        out = head.rescore(base, features, valid, joint)
        self.assertEqual(out.argmax(-1).tolist(), [[2], [0]])
        torch.testing.assert_close(
            out[:, :, 0] - out[:, :, 1:].amax(-1),
            base[:, :, 0] - base[:, :, 1:].amax(-1),
        )
        self.assertTrue(torch.equal(out[:, :, -1], base[:, :, -1]))

    def test_serving_bundle_uses_parent_bank_and_token_heads(self):
        p = RuleReader(10).eval()
        m = FactRanker(10).eval()
        missing, extra = m.load_state_dict(p.state_dict(), strict=False)
        self.assertFalse(extra)
        self.assertEqual(
            set(missing), {k for k, v in m.named_parameters() if v.requires_grad}
        )
        with torch.no_grad():
            m.rank_facts[-1].weight.normal_()
            served = SpanPolicy.from_bundle(
                {
                    "sentence_reasoner": True,
                    "fact_ranker": True,
                    "inputs": 10,
                    "weights": m.state_dict(),
                }
            ).eval()
            x = torch.randn(1, 7, 10)
            g = torch.tensor([[0, 0, 1, 1, 2, 2, 2]])
            day = torch.tensor([[[0.0, 0.1, 0.4, 0.5, 0.0]]])
            field = torch.tensor([[[0.2, 0.8, 0.0]]])
            a = p.publish(x, g)
            b = served.publish(x, g)
            for i, j in zip(a, b, strict=True):
                torch.testing.assert_close(i, j)
            old, left, right = p(a, day, field)
            scores, start, end = served(b, day, field)
            torch.testing.assert_close(start, left)
            torch.testing.assert_close(end, right)
            torch.testing.assert_close(
                scores[:, :, 0] - scores[:, :, 1:].amax(-1),
                old[:, :, 0] - old[:, :, 1:].amax(-1),
            )
