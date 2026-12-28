import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_link_cells import LinkCells, cells, extra_support, sample


class CellTests(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(
            heights=np.array([20]),
            pairs=[[0, 1]],
            pitch=10,
            width=3,
            depth=20,
            orient=lambda x: x,
            axis=0,
            cut=1,
            response=None,
        )
        self.image = np.zeros((40, 160, 3), "B")
        self.image[:, :, 0] = 200
        self.boxes = [(12, 10, 15, 20), (125, 10, 15, 20)]

    def test_fragmented_support_and_reflection(self):
        fragments = [(12, 10, 12, 8), (13, 22, 14, 8), self.boxes[1]]
        regions = list(cells(self.b, fragments, 160, 15))
        self.assertEqual(regions[0], ((12, 10, 15, 10), 0))
        self.assertEqual(regions[-1], ((125, 20, 15, 10), 1))
        self.image[10, 12, 0] = 20
        self.assertEqual(sample(self.image, *regions[0])[0, -1, 0], 20)
        self.assertIsNone(sample(self.image, (-1, 10, 15, 10), 0))

    def test_separate_support_vs_fragment(self):
        def detect(box):
            return extra_support(
                self.b, [self.boxes[0], box, self.boxes[1]], self.image, 15
            )

        self.assertIsNone(detect((28, 10, 15, 20)))
        self.assertIsNone(detect((70, 10, 4, 5)))
        self.image[:, 85:90] = 255
        self.assertEqual(detect((70, 10, 15, 20)), (70, 7, 20, 26))

    @patch("normal_parts.site_link_cells.ends")
    def test_recover_one_cell_without_overwriting_prior(self, ends):
        ends.return_value = self.boxes
        model = LinkCells.learn(self.b, [self.image], [self.image], 42, "direct")
        prior = np.zeros(self.image.shape[:2], bool)
        self.assertIs(model.predict(self.b, self.image, prior), prior)
        self.image[20:30, 125:140] = 100
        expected = prior.copy()
        expected[20:30, 125:140] = True
        np.testing.assert_array_equal(
            model.predict(self.b, self.image, prior), expected
        )
        prior[0, 0] = True
        self.assertIs(model.predict(self.b, self.image, prior), prior)

    @patch("normal_parts.site_link_cells.ends")
    def test_seeded_fit_and_healthy_calibration(self, ends):
        ends.return_value = self.boxes
        before = torch.random.get_rng_state()
        model = LinkCells.learn(self.b, [self.image], [self.image], 7, "learned")
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertIsNone(model.damaged(self.b, self.image, self.boxes))
        self.image[10:20, 6:32] = 120
        self.assertEqual(
            model.damaged(self.b, self.image, self.boxes), (12, 10, 15, 10)
        )
        self.assertIsNone(LinkCells.learn(self.b, [self.image], [], 42, "learned"))
