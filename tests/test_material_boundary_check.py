import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from material_boundary_check import screen
from material_boundary_review import BoundaryReview


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        image = self.root / "test" / "logical_anomalies" / "sample.png"
        image.parent.mkdir(parents=True)
        image.touch()
        self.key = "logical_anomalies/sample"
        self.small = np.zeros((10, 10), bool)
        self.small[1, 1:3] = True
        self.large = self.small.copy()
        self.large[2, 1:3] = True
        self.review = BoundaryReview(None, 0, lambda im, prior: self.large)
        self.review.color = lambda im: self.small.copy()
        for name, result in [
            ("load_normals", []),
            ("BoundaryReview.fit", self.review),
            ("read", np.zeros((10, 10, 3), np.uint8)),
        ]:
            active = patch("material_boundary_check." + name, return_value=result)
            active.start()
            self.addCleanup(active.stop)

    def test_scoring_follows_selection(self):
        with patch(
            "material_boundary_check.load_mask", return_value=self.large
        ) as truth:
            for area in (0, 1, 3):
                self.assertEqual(screen(self.root, 42, {self.key: area}), {})
            truth.assert_not_called()
            self.assertEqual(
                screen(self.root, 42, {self.key: 2}), {self.key: [[4, 2, 2], [4, 4, 4]]}
            )
            truth.assert_called_once()

    def test_refuse_incomplete_screen(self):
        with self.assertRaises(ValueError):
            screen(self.root, 42, {})
