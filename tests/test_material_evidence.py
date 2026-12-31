import unittest
from unittest.mock import Mock

import numpy as np
import torch

from material_evidence import LearnedReview, MaterialEvidence, examples, train_gate
from material_evidence_check import probes, summarize


class EvidenceTests(unittest.TestCase):
    def test_gain_counts_non_candidates(self):
        report = summarize([[5, 10, 30], [10, 25, 15]], 5)
        self.assertEqual(report["mean_joint"], [7.5, 17.5, 22.5])
        self.assertEqual(report["mean_gain_all"], 2)
        self.assertEqual((report["improved"], report["worse"]), (1, 1))
        self.assertIsNone(summarize([], 0)["mean_gain_all"])
        self.assertEqual(summarize([], 2)["mean_gain_all"], 0)
        with self.assertRaises(ValueError):
            summarize([[0, 1, 2]], 0)

    def test_decision_reverses_with_direction_and_texture(self):
        view = np.zeros((40, 20), np.uint8)
        view[20:] = 20
        inside = np.ones_like(view, bool)
        data = examples([view] * 40, inside, [19] * 40, 31)
        before = torch.get_rng_state()
        predict = train_gate(data, 7)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        np.testing.assert_array_equal(predict(data[:, 0]), False)
        np.testing.assert_array_equal(predict(data[:, 1]), True)
        np.testing.assert_array_equal(predict(data), train_gate(data, 7)(data))

    def test_no_matching_columns(self):
        inside = np.eye(10, dtype=bool)
        self.assertEqual(examples([inside], inside, [4], 42).shape, (0, 2, 4))

    def test_review_uses_only_new_area(self):
        patch = np.eye(6, dtype=bool)
        image = np.zeros((6, 6, 3), np.uint8)
        evidence = Mock()
        review = LearnedReview(None, 0, lambda im, empty: ~patch, evidence)
        evidence.accepts.return_value = False
        self.assertIs(review.extend(image, patch), patch)
        evidence.accepts.return_value = True
        self.assertTrue(review.extend(image, patch).all())
        np.testing.assert_array_equal(evidence.accepts.call_args.args[1], ~patch)
        review.transition = lambda im, empty: patch
        self.assertIs(review.extend(image, patch), patch)
        self.assertEqual(evidence.accepts.call_count, 2)

    def test_rotation_and_empty_support(self):
        random = np.random.default_rng(42)
        image = random.integers(0, 256, (80, 120, 3), dtype=np.uint8)
        extra = np.zeros((80, 120), bool)
        record = Mock(return_value=True)
        model = MaterialEvidence(0, 10, record)
        self.assertFalse(model.accepts(image, extra))
        record.assert_not_called()
        extra[8:24, 8:56] = True
        model.accepts(image, extra)
        model.turn = 3
        model.accepts(np.rot90(image), np.rot90(extra))
        np.testing.assert_allclose(*[args.args[0] for args in record.call_args_list])

    def test_reflection_changes_only_one_side(self):
        image = np.zeros((40, 60, 3), np.uint8)
        image[20:] = 100
        for turn in (0, 1, 2, 3):
            result = list(
                probes(np.rot90(image, -turn), turn, np.ones((10, 15), bool), 4)
            )
            self.assertEqual(len(result), 2)
            for changed, extra in result:
                self.assertTrue((changed[extra] != np.rot90(image, -turn)[extra]).all())
                self.assertEqual(
                    np.count_nonzero(changed != np.rot90(image, -turn)), image.size // 2
                )
