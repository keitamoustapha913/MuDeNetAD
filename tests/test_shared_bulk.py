import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_bulk import Bulk, Inspector


class BulkTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 90, 3), "B")
        self.image[20:40, 20:40, 1] = 160
        self.image[29:33, 40:70, 1] = 160
        self.prior = self.image[..., 1] > 0
        self.model = Bulk(50, 250, 5, 6)

    def test_learn_from_both_healthy_splits(self):
        parts = SimpleNamespace(typical=250, threshold=50)
        material = SimpleNamespace(model=SimpleNamespace(parts=parts))
        train = self.image.copy()
        train[30:] = 0
        model = Bulk.learn(material, [train] * 30, [self.image])
        self.assertEqual(model.radius, 5)
        self.assertEqual(model.peak, 10)
        self.assertIs(model.options(self.image, self.prior)["complete"], self.prior)
        self.assertIsNone(Bulk.learn(None, [train], [self.image]))
        self.assertIsNone(Bulk.learn(material, [train], []))

    def test_remove_thin_neighbor(self):
        prior = self.prior.copy()
        out = self.model.options(self.image, prior)["complete"]
        self.assertTrue(out[30, 30])
        self.assertFalse(out[30, 55])
        np.testing.assert_array_equal(prior, self.prior)

    def test_preserve_absent_distant_and_large_warnings(self):
        for old in (
            np.zeros_like(self.prior),
            np.roll(self.prior, 40, axis=0),
            np.ones_like(self.prior),
        ):
            self.assertIs(self.model.options(self.image, old)["complete"], old)

    def test_small_proposal_only_changes_control(self):
        model = Bulk(50, 600, 5, 6)
        masks = model.options(self.image, self.prior)
        self.assertFalse(masks["local"][30, 55])
        self.assertIs(masks["complete"], self.prior)

    def test_inspector_fallback(self):
        base = SimpleNamespace(predict=lambda image: self.prior)
        self.assertIs(Inspector(base, None).predict(self.image), self.prior)
        self.assertFalse(Inspector(base, self.model).predict(self.image)[30, 55])
