import unittest
from unittest.mock import Mock, patch

import numpy as np

from context_cell_review import ReviewedCells


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.model = ReviewedCells.__new__(ReviewedCells)
        self.model.layout = (None, 90)
        self.model.separator = Mock()
        self.model.inspector = Mock()
        self.model.inspector.base.limit = 0
        self.model.bend = Mock()
        self.model.region = None
        self.image = np.zeros((8, 8, 3), np.uint8)
        self.mask = np.ones((8, 8), bool)

    @patch("context_cell_review.cells")
    def test_vacancy(self, cells):
        cells.return_value = (None, np.array([1, 100]), [])
        self.assertIs(self.model.review(self.image, self.mask), self.mask)
        self.model.bend.predict.assert_not_called()

    @patch("context_cell_review.cells")
    @patch("context_cell_review.scores")
    @patch("context_cell_review.proposals")
    def test_pair(self, proposals, scores, cells):
        cells.return_value = (None, np.array([100, 100]), [0, 1])
        scores.return_value = np.array([1, 1])
        self.assertIs(self.model.review(self.image, self.mask), self.mask)
        proposals.assert_not_called()
        scores.return_value = np.array([-1, 1])
        half = self.mask.copy()
        half[:4] = False
        proposals.return_value = [{0: half}]
        np.testing.assert_array_equal(self.model.review(self.image, self.mask), half)
        self.assertEqual(proposals.call_args.args[2], [1])

    @patch("context_cell_review.collect", return_value=(None, []))
    @patch("context_cell_review.patches", return_value=(None, None))
    def test_empty(self, *args):
        self.model.bend.predict.return_value = {0: self.mask}
        np.testing.assert_array_equal(
            self.model.review(self.image, ~self.mask), self.mask
        )
