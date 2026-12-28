import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_recolored import Recolored, fields


class RecoloredTests(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((11, 11), "f")
        self.body[3:8, 3:8] = 1
        self.end = np.zeros_like(self.body)
        self.end[5, 8:11] = 1
        self.outline = (self.body + self.end).astype("B")
        self.bank = [(self.body, self.end, self.outline)]
        self.image = np.zeros((21, 35, 3), "B")
        self.image[9, 22:25] = 255
        self.mask = np.zeros(self.image.shape[:2], bool)
        self.mask[7:12, 17:22] = True
        self.unseen = Mock()
        self.unseen.predict.return_value = self.mask

    def test_overlap_target_and_translation(self):
        truth = self.mask.copy()
        truth[9, 22:25] = True
        grid, corner = fields(self.image, self.mask, self.bank, 3, truth)
        self.assertEqual(corner, (11, 1))
        np.testing.assert_allclose(grid[0, 3, 3], [1, 1, 1], atol=1e-5)
        model = Recolored(self.bank, 3, lambda features: features[..., 0:1])
        np.testing.assert_array_equal(
            model.predict(self.unseen, self.image, self.mask), truth
        )

    def test_only_revise_color_warnings_with_confident_matches(self):
        net = Mock(return_value=torch.tensor([[[[0.7]]]]))
        model = Recolored(self.bank, 3, net)
        self.assertIs(model.predict(self.unseen, self.image, self.mask), self.mask)
        self.unseen.predict.return_value = ~self.mask
        self.assertIs(model.predict(self.unseen, self.image, self.mask), self.mask)
        self.assertEqual(net.call_count, 1)

    def test_no_extension_declines_training(self):
        fragment = Mock(template=self.mask, appearance=np.zeros_like(self.mask))
        self.assertIsNone(Recolored.learn(None, fragment, [], 7))
