import unittest

import numpy as np

from normal_parts.agreement_inspector import vote
from normal_parts.local_ballot import damage, resolve


class LocalBallotTest(unittest.TestCase):
    def test_vote_and_consensus(self):
        rng = np.random.default_rng(42)
        for rate in (0, 0.01, 0.2, 0.6, 1):
            masks = rng.random((6, 40, 40)) < rate
            choices = dict(resolve(masks, rng.random((40, 40)), (0.5, 0.95, 0.999)))
            np.testing.assert_array_equal(choices["vote"], vote(masks))
            for m in choices.values():
                self.assertFalse((m & ~masks.any(0)).any())
                self.assertFalse((~m & masks.all(0)).any())
            np.testing.assert_array_equal(
                choices["adjust"], choices["trim"] | (choices["add"] & ~choices["vote"])
            )

    def test_synthetic_pairs(self):
        rng = np.random.default_rng(13)
        crop = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        saved = crop.copy()
        for _ in range(30):
            im, target = damage(crop, rng)
            self.assertTrue(((target >= 0) & (target <= 1)).all())
            self.assertEqual(im.shape, crop.shape)
            self.assertTrue(target.any())
        np.testing.assert_array_equal(saved, crop)

    def test_audit_midrange_only_and_impossible_edits(self):
        from normal_parts.local_ballot_results import audit

        keys = ["structural_anomalies/a", "logical_anomalies/a"]
        reference = {k: [[65], [0], [1]] for k in keys}
        group = {
            name: {k: [1, int(name == "decide"), int(name == "decide")] for k in keys}
            for name in ("vote", "decide", "trim", "adjust", "add")
        }
        data = {"limits": [0, 1, 2], "groups": [group, group]}
        self.assertEqual(len(list(audit(data, reference))), 2)
        group["adjust"][keys[0]] = [1, 1, 1]
        with self.assertRaises(ValueError):
            list(audit(data, reference))
