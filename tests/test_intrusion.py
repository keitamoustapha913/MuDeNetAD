import unittest

import torch

from context_intrusion import fields, learn, occlude, power


class IntrusionTests(unittest.TestCase):
    def test_synthetic_occlusion_preserves_uncovered_pixels(self):
        x = torch.zeros(16, 2, 32, 32)
        donor = x.clone()
        donor[:, :, 5:18, 8:17] = 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            z, labels = occlude(x, donor, 0.5)
        self.assertTrue(labels.any())
        self.assertTrue((z * labels).any())
        self.assertFalse((z * (1 - labels)).any())
        self.assertTrue(((0 <= z) & (z <= 1)).all())
        self.assertFalse(occlude(x, x, 0.5)[1].any())

    def test_repeatable_fit_and_output(self):
        bank = torch.linspace(0, 1, 4 * 2 * 32 * 32).reshape(4, 2, 32, 32)
        rng = torch.get_rng_state()
        scores = [fields(learn(bank, 0.5, 42, steps=2), bank) for _ in range(2)]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue((scores[0] == scores[1]).all())
        self.assertEqual(scores[0].shape, (4, 32, 32))
        self.assertTrue((power(scores[0]) > 0).all())

    def test_strongest_and_validation_cutoff(self):
        import numpy as np

        from context_intrusion import strongest

        sites = [(0, (0, 0, 2, 2)), (0, (2, 0, 4, 2))]
        maps = np.array([np.zeros((2, 2)), np.ones((2, 2))])
        self.assertIsNone(strongest(maps, sites, 4, (2, 4), (2, 4)))
        field = strongest(maps, sites, 3, (2, 4), (2, 4))
        self.assertFalse(field[:, :2].any())
        self.assertTrue(field[:, 2:].all())

    def test_review_and_replay_agree(self):
        from unittest.mock import Mock

        import numpy as np

        from context_intrusion import review
        from context_intrusion_audit import replace

        for route, n in [("cells", 6), ("cells", 2), ("direction", 6)]:
            model = Mock()
            model.predict.return_value = (np.arange(16).reshape(4, 4) < n) * 0.4
            mask = np.arange(16).reshape(4, 4) >= 8
            result = review(model, route, mask, None)
            data = ["product", 1, 2, {"photo": [route, [[3, 0, 8]]]}]
            proposals = [
                "product",
                1,
                1,
                1,
                {"photo": [[3, min(n, 3), n], [3, 0, 0], [3, 0, 0]]},
            ]
            rows, changed = replace(data, proposals, 0, True)
            self.assertEqual(rows["photo"][2], int(result.sum()))
            self.assertEqual(bool(changed), route == "cells" and n == 6)
            proposals[2] = 0
            with self.assertRaises(ValueError):
                replace(data, proposals, 0, True)

    def test_extend_requires_shared_location(self):
        import numpy as np

        from context_intrusion import extend

        mask = np.arange(12) < 4
        field = np.arange(12) >= 8
        self.assertIs(extend("cells", mask, field), mask)
        self.assertIs(extend("clear", mask, mask), mask)
        self.assertIs(extend("cells", mask, None), mask)
        both = extend("cells", mask, np.roll(mask, 2))
        np.testing.assert_array_equal(both, np.arange(12) < 6)

    def test_direct_audit_preserves_original_evidence(self):
        from context_intrusion_live_audit import checked

        before = ["product", 1, 2, {"x": ["cells", [[8, 4, 6]]]}]
        data = ["product", 1, 2, {"x": ["cells", [8, 4, 6], {"2": [8, 6, 9]}]}]
        old, single, pair = checked(data, before)
        self.assertEqual(old, single)
        self.assertEqual(pair["x"], [8, 6, 9])
        for bad in ([8, 3, 7], [8, 6, 7], [9, 6, 9], [8, 6, 20]):
            data[-1]["x"][2]["2"] = bad
            with self.assertRaises(ValueError):
                checked(data, before)
