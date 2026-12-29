import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_set_edit as edit


class SetEditTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(12, 3, 5)).astype("f")

    def test_edit_cardinalities_and_donor(self):
        groups, active = edit.simulate(torch.from_numpy(self.x), 8)
        counts = active.sum(1).reshape(4, -1)
        torch.testing.assert_close(
            counts, torch.tensor([3, 2, 4, 3])[:, None].expand_as(counts)
        )
        self.assertTrue(active[16:, -1].all())
        self.assertFalse(active[:16, -1].any())
        for part in groups.chunk(4):
            torch.testing.assert_close(part, groups[:8])

    def test_set_order_and_padding(self):
        net = edit.fit(self.x, 42, steps=4)
        active = np.ones((len(self.x), 3), bool)
        active[:, -1] = False
        labels, points = edit.infer(net, self.x, active)
        x = self.x.copy()
        x[:, -1] = 100
        order = [2, 0, 1]
        other, scores = edit.infer(net, x[:, order], active[:, order])
        np.testing.assert_allclose(labels, other, atol=1e-6)
        np.testing.assert_allclose(points[:, order], scores, atol=1e-6)
        self.assertTrue(np.isneginf(scores[:, 0]).all())

    def test_fit_does_not_change_rng_or_data(self):
        state = torch.get_rng_state()
        original = self.x.copy()
        for shuffle in (False, True):
            a = edit.fit(self.x, 7, steps=3, shuffle=shuffle)
            b = edit.fit(self.x, 7, steps=3, shuffle=shuffle)
            torch.testing.assert_close(a.state_dict(), b.state_dict())
        torch.testing.assert_close(state, torch.get_rng_state())
        np.testing.assert_array_equal(original, self.x)

    def test_direct_count_and_validation_ties(self):
        active = np.array([[1, 0, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]], bool)
        data = None, self.x[:4], active
        logits = np.zeros((4, 4))
        logits[:, 3] = [10, 10, 1, 2]
        with patch.object(
            edit, "infer", side_effect=[(logits.clip(max=1), None), (logits, None)]
        ):
            labels, _ = edit.classify(None, data, data, 2)
        np.testing.assert_array_equal(labels, [1, 2, 0, 3])

    def test_interchangeable_candidates(self):
        active = np.array([True, True, True, False])
        result = edit.plausible(np.array([1.0, -3.0, 1.0, -np.inf]), active)
        np.testing.assert_array_equal(result, [True, False, True, False])
        self.assertFalse(edit.plausible(np.full(4, -np.inf), ~np.ones(4, bool)).any())

    def test_template_polarity_and_selection(self):
        crops = np.zeros((128, 9, 9), dtype=np.uint8)
        crops[:64, 2:7, 2:7] = 200
        crops[64:] = 255
        crops[64:, 3:6, 3:6] = 10
        bank = crops, np.repeat([[0.0], [1.0]], 64, axis=0)
        self.assertEqual(edit.shape(bank, np.array([0.0])).sum(), 25)
        self.assertEqual(edit.shape(bank, np.array([1.0])).sum(), 9)

    def test_mobile_route_rejects_misaligned_counts(self):
        from normal_parts import site_set_route as router

        records = {
            key: [(1, 0, 1, 0, 0), (0, 1, 2, 2, 2), (0, 0, 4, 3, 2)]
            for key in router.METHODS
        }
        hit = np.array([[0, 0], [1, 1]])
        result = router.route(None, None, records, None, hit)
        self.assertEqual(result.shape, (2, len(router.METHODS), 3))
        np.testing.assert_array_equal(result[:, 0], [[1, 0, 0], [2, 2, 2]])
        with self.assertRaises(ValueError):
            router.route(None, None, records, None, hit[::-1])

    def test_declined_route_retains_pattern_masks(self):
        from normal_parts import site_set_route as router

        base = np.eye(2, dtype=bool)
        area = np.ones((2, 2), int)
        hit = np.array([[0, 0], [0, 1]])
        result = router.route(base, (np.ones(4), [~base]), None, area, hit)
        np.testing.assert_array_equal(result[:, 0], [[1, 0, 0], [1, 1, 1]])
        np.testing.assert_array_equal(result[:, 0], result[:, -1])
