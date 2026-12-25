import copy
import itertools
import unittest

import numpy as np

from normal_parts.response_candidates import Ranker, peaks
from normal_parts.response_candidates_results import audit, choices
from normal_parts.spatial_response import region


class ResponseCandidatesTest(unittest.TestCase):
    def test_first_matches_and_masks_are_disjoint(self):
        field = np.random.default_rng(4).exponential(size=(48, 64)).astype("f")
        items = list(peaks(field))
        self.assertEqual(len(items), 10)
        peak, mask = region(field, field.shape)
        self.assertEqual(peak, items[0][0])
        np.testing.assert_array_equal(mask, items[0][1])
        self.assertLessEqual(np.sum([m for _, m in items], axis=0).max(), 1)
        self.assertTrue(all(a[0] >= b[0] for a, b in itertools.pairwise(items)))

    def test_plateau_is_one_region(self):
        items = list(peaks(np.zeros((12, 12), "f")))
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0][1].all())

    def test_ranker_repeatability(self):
        examples = [([0, 2], 0.0), ([1, 2], 0.9)] * 4
        scores = [
            Ranker.fit(examples, 7, steps=80).scores([[0, 2], [1, 2]]) for _ in range(2)
        ]
        self.assertEqual(*scores)
        self.assertGreater(scores[0][1], scores[0][0])

    def test_calibration_and_diagnostic_are_separate(self):
        items = [[0, 12, 8, 0.6], [2, 5, 7, 0.8], [5, 6, 6, 0.5]]
        results = dict(choices(7, items, (8, 0.55)))
        self.assertEqual(results["peak_accepted"], (0, 0))
        self.assertEqual(results["learned_accepted"], [2, 5])
        self.assertEqual(results["learned_union"], (2, 17))
        self.assertEqual(results["learned_gate_other_mask"], [0, 12])
        self.assertEqual(results["peak_gate_other_mask"], (0, 0))
        self.assertEqual(results["oracle3"], [5, 6])

    def test_reject_double_counting_and_changed_control(self):
        old = {
            "validation": [{"hidden": 5}],
            "images": {"a": [4, {"hidden": [3, 6, 8]}]},
            "stress": {},
        }
        rec = {
            "validation": [[5, 0.1]],
            "images": {"a": [4, [[3, 6, 8, 0.8], [1, 2, 6, 0.2]]]},
            "stress": {},
        }
        audit(rec, old)
        for i, j, value in ((0, 2, 9), (1, 0, 2), (1, 3, float("nan")), (1, 2, 10)):
            altered = copy.deepcopy(rec)
            altered["images"]["a"][1][i][j] = value
            with self.assertRaises(ValueError):
                audit(altered, old)

    def test_inference_uses_strict_cutoff_and_disjoint_union(self):
        from unittest.mock import Mock

        im = np.zeros((2, 2, 3))
        first = np.eye(2, dtype=bool)
        ranker = Mock()
        ranker.candidates.return_value = [([], first, 0.6), ([], ~first, 0.9)]
        args = ranker, None, None, im
        self.assertFalse(Ranker.predict(*args, 0.9).any())
        np.testing.assert_array_equal(Ranker.predict(*args, 0.5), ~first)
        self.assertTrue(Ranker.predict(*args, 0.5, union=True).all())
