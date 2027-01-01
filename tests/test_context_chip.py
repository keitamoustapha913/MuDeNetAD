import unittest

import numpy as np
import torch

from context_chip import bodies, damage, estimates, learn
from context_chip_audit import merge


class ChipTest(unittest.TestCase):
    def test_isolate(self):
        tiles = np.zeros((2, 57, 57, 3), np.uint8)
        tiles[0, 25:30, 24:32, 0] = 255
        tiles[0, 20, 20, 0] = 255
        self.assertEqual(bodies(tiles, 90).sum().item(), 40)

    def test_damage(self):
        bank = torch.zeros(24, 31, 31)
        bank[:, 12:19, 5:25] = 1
        for adjust in (True, False):
            visible, hidden = damage(bank, adjust)
            self.assertEqual(visible.shape, bank.shape)
            self.assertGreater(float(hidden.sum()), 0)
            self.assertEqual(float(hidden[:8].sum()), 0.0)
            if not adjust:
                torch.testing.assert_close(visible + hidden, bank)
        state = torch.get_rng_state()
        a, b = [estimates(learn(bank, 42, steps=2), bank) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(float((a * bank).sum()), 0.0)

    def test_priority(self):
        rows = {"a": ["direction", [20, 0, 5]], "b": ["cells", [20, 3, 7]]}
        alerts = {k: [20, 9, 10] for k in rows}
        self.assertEqual(
            merge(rows, alerts, "direction"), {"a": alerts["a"], "b": rows["b"][1]}
        )
        with self.assertRaises(ValueError):
            merge(rows, {"c": [1, 1, 1]}, "priority")

    def test_distance(self):
        from context_chip_review import distances

        bank = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 1.0]]])
        x = torch.tensor(
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[1.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [1.0, 1.0]],
            ]
        )
        torch.testing.assert_close(distances(bank, x), torch.tensor([2.0, 0.0, 1.0]))

    def test_selected_policy(self):
        from unittest.mock import Mock

        from context_chip_review import ChipInspector, ChipReview

        review = ChipReview.__new__(ChipReview)
        mask = np.eye(8, dtype=bool)
        original = ~mask
        review.options = Mock(return_value=[{}, {0: original}, {0: mask}])
        base = Mock()
        inspector = ChipInspector(base, review)
        image = np.zeros((8, 8, 3), np.uint8)
        for route in ["cells", "absence", "brightness", "color"]:
            base.inspect.return_value = route, original
            self.assertIs(inspector.predict(image, mask.shape), original)
        review.options.assert_not_called()
        for route in ["clear", "direction"]:
            base.inspect.return_value = route, original
            np.testing.assert_array_equal(inspector.predict(image, mask.shape), mask)
        review.options.return_value = [{}, {}, {}]
        self.assertIs(inspector.predict(image, mask.shape), original)
