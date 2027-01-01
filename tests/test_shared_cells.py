import unittest

import numpy as np

from normal_parts.shared_cells import discover, tiles
from normal_parts.shared_dividers import ArrayInspector, profiles


class TestCells(unittest.TestCase):
    def test_silent_without_pattern(self):
        images = np.zeros((3, 160, 320, 3), np.uint8)
        self.assertIsNone(ArrayInspector.learn(images, images, 7))

    def test_grid_size_from_image(self):
        im = np.zeros((200, 320, 3), np.uint8)
        im[:, 20:301:56] = 255
        im[10:191:60] = 255
        axes = discover([im, im])
        self.assertEqual(tiles(im, axes)[0].shape, (15, 32, 32, 3))
        self.assertEqual(profiles(im, axes)[0].shape, (22, 32, 22, 3))

    def test_both_warnings(self):
        from unittest.mock import Mock

        x = np.eye(2, dtype=bool)
        inspector = ArrayInspector(Mock(), Mock())
        inspector.cells.predict.return_value = x
        inspector.dividers.predict.return_value = ~x
        self.assertTrue(inspector.predict(None).all())

    def test_replay(self):
        from normal_parts.shared_cells_report import combine, read, report, summary

        for seed, hits, alarms in ((42, 365, 14), (7, 369, 24)):
            base, eligible = read(seed)
            self.assertEqual([p for p, x in eligible.items() if x], ["pushpins"])
            stats = report(combine(base, eligible, f"{seed}_joint", True))
            self.assertEqual(summary(stats["products"]["pushpins"])[4:], [91, 0])
            self.assertEqual(summary(stats["all"])[4:], [hits, alarms])
