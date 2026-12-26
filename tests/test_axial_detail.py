import unittest

import numpy as np

from normal_parts.axial_detail import Anchors, distort, support
from normal_parts.axial_detail_results import compare


class TestAxialDetail(unittest.TestCase):
    def test_learned_trace(self):
        views = np.full((8, 48, 64, 3), 20, np.uint8)
        self.assertIsNone(support(views))
        views[:4, 23:26, 14:42] = 180
        end, ids = support(views)
        self.assertEqual(end, 41)
        np.testing.assert_array_equal(ids, np.arange(4))
        for bend in (True, False):
            edited, mask = distort(views[0], end, np.random.default_rng(42), bend)
            self.assertTrue(mask.any())
            np.testing.assert_array_equal(edited[:, :12], views[0, :, :12])
            self.assertGreater((edited != views[0]).sum(), 0)
            self.assertTrue((mask >= 0).all() and (mask <= 1).all())

    def test_decline_flat(self):
        table = np.zeros(32**3)
        images = np.zeros((8, 80, 100, 3), np.uint8)
        self.assertIsNone(Anchors.learn(images, table))

    def test_alignment(self):
        table = np.zeros(32**3)
        table[-1] = 0.9
        im = np.zeros((120, 120, 3), np.uint8)
        im[50:60, 34:84] = 255
        model = Anchors.learn(np.stack([im] * 8), table)
        for image in (im, np.rot90(im)):
            views, frames = model.views(image)
            self.assertEqual(len(frames), 2)
            self.assertTrue((views[:, 24, 5] > 0).all())
            self.assertTrue((views[:, 24, 30] == 0).all())
            centers = [f @ [-8, 24, 1] for f in frames]
            np.testing.assert_allclose(centers[0], centers[1], atol=1)

    def setUp(self):
        self.prior = {
            "good/a": [0, 0, 0],
            "logical_anomalies/b": [3, 2, 2],
            "structural_anomalies/c": [4, 0, 7],
        }
        self.counts = {
            k: [t, [h, p] if k.startswith("logical") else [0, 0], None, None]
            for k, (t, h, p) in self.prior.items()
        }
        self.record = {
            "end": 40,
            "limits": {"0.9": 1, "0.98": 2, "1.0": 3},
            "images": {
                k: [t, {"wide_0.9": [min(t, 3), 4]}]
                for k, (t, h, p) in self.prior.items()
            },
        }

    def test_protect_counts(self):
        result = compare(self.prior, self.counts, self.record)
        self.assertEqual(
            result["wide_0.9_surface"]["changed"], ["good/a", "structural_anomalies/c"]
        )
        self.assertEqual(result["wide_0.9_empty"]["changed"], ["good/a"])
        self.assertEqual(len(result["wide_0.9_always"]["changed"]), 3)

    def test_invalid_masks(self):
        self.record["images"]["good/a"][1]["core_0.9"] = [0, 5]
        with self.assertRaises(ValueError):
            compare(self.prior, self.counts, self.record)

    def test_invalid_threshold(self):
        self.record["images"]["good/a"][1]["wide_1.0"] = [0, 4]
        with self.assertRaises(ValueError):
            compare(self.prior, self.counts, self.record)

    def test_protect_inventory_and_skip_empty(self):
        from unittest.mock import Mock

        from normal_parts.axial_detail import AxialFallback

        prior = Mock()
        original = np.eye(5, dtype=bool)
        prior.predict.return_value = original
        counts = prior.prior.surplus.counts
        detector = Mock()
        proposed = ~original
        model = AxialFallback(prior, detector)
        detector.masks.return_value = {"core_1.0": proposed}
        counts.predict.return_value = original
        self.assertIs(model.predict(None), original)
        counts.predict.return_value = np.zeros_like(original)
        self.assertIs(model.predict(None), proposed)
        detector.masks.return_value = {"core_1.0": np.zeros_like(original)}
        self.assertIs(model.predict(None), original)
        self.assertIs(AxialFallback(prior, None).predict(None), original)
