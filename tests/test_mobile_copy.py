import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.mobile_copy import calibrate, channels, insert, outlines, responses


class CopyTests(unittest.TestCase):
    def test_insert_reproducible_and_local(self):
        image = np.full((20, 20, 3), 80, "B")
        mask = np.zeros((20, 20), "f")
        mask[6:14, 6:14] = 1.0
        bank = [(image, mask, np.array([10.0, 10.0]))]
        gray = np.full((72, 72), 30, "B")
        a, t = insert(gray, bank, np.random.default_rng(42))
        b, u = insert(gray, bank, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(t, u)
        self.assertTrue(t.any())
        self.assertTrue((a[t > 0] != 30).any())
        self.assertTrue((gray == 30).all())
        self.assertLess((a != gray).sum(), gray.size // 2)

    def test_expected_parts_form_separate_channel(self):
        gray = np.full((32, 32), 80, "B")
        mask = np.eye(32, dtype=bool)
        x = channels(gray, mask)
        self.assertTrue((x[:, :, 1] == 128).all())
        np.testing.assert_array_equal(x[:, :, 2], mask * 255)

    def test_exclude_visible_part(self):
        model = Mock()
        im = np.zeros((64, 64, 3), "B")
        mask = np.zeros(im.shape[:2], bool)
        mask[8:24, 8:24] = True
        model.long_mask.return_value = mask
        model.compact.return_value = np.zeros_like(mask)
        model.region = ~model.compact.return_value
        net = Mock()
        net.raw.return_value = np.where(mask, 6.0, -2.0).astype("f")
        opts = responses(model, net, im)
        self.assertEqual(opts["free0"][0], 0)
        self.assertEqual(opts["any4"][0], 256)
        self.assertTrue(all(not v.any() for v in outlines(opts["free0"][1])))

    @patch("normal_parts.mobile_copy.responses")
    def test_calibrate_separately(self, f):
        f.side_effect = [
            {"a": (2, None), "b": (4, None)},
            {"a": (6, None), "b": (1, None)},
        ]
        self.assertEqual(calibrate(None, None, [1, 2]), {"a": 6, "b": 4})
        with self.assertRaises(ValueError):
            calibrate(None, None, [])


class FeatureTests(unittest.TestCase):
    def test_features_do_not_count_excluded_pixels(self):
        from normal_parts.mobile_copy import distances, fit_distance

        metric = fit_distance([np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])])
        d = distances(
            np.array([[[1.0, 2.0], [9.0, 9.0], [9.0, 9.0]]]),
            np.array([[True, False, True]]),
            metric,
        )
        self.assertTrue(np.isfinite(d).all())
        self.assertEqual(d[0, 0], 0)
        self.assertEqual(d[0, 1], 0)
        self.assertGreater(d[0, 2], 0)

    def test_extent_rules_require_normal_registration(self):
        from normal_parts.mobile_copy import choose, limits_from

        limits = limits_from([[0.8, {"0": 100, "1": 50, "2": 10, "3": 4}]])
        weak = {"0": 200, "1": 70, "2": 4, "3": 0}
        self.assertIsNone(choose(weak, limits, 0.7, 0))
        self.assertEqual(choose(weak, limits, 0.9, 0), ("0", 2))
        self.assertIsNone(choose(weak, limits, 0.9, 3300))
        strong = {"0": 200, "1": 160, "2": 60, "3": 12}
        self.assertEqual(choose(strong, limits, 0.9, 3500), ("1", 0))
        self.assertIsNone(choose(strong, limits, 0.9, 0))
        self.assertIsNone(choose(strong, limits, 0.9, 9999))
        self.assertIsNone(choose({**strong, "3": 4}, limits, 0.9, 3500))

    def test_replay_preserves_input_and_ignores_hits(self):
        from normal_parts.mobile_copy_results import replay

        rows = {"a": {"i": [20, 0, 0]}}
        peaks = {"0": 100, "1": 50, "2": 10, "3": 4}
        opts = {
            k: [v, [0, v * 16], [0, v * 16], [0, v * 16]]
            for k, v in {"0": 200, "1": 70, "2": 4, "3": 0}.items()
        }
        data = {"a": {"cal": [[0.7, peaks]], "images": {"i": [20, 0.9, opts]}}}
        self.assertEqual(replay(rows, data)["a"]["i"], [20, 0, 3200])
        self.assertEqual(rows["a"]["i"], [20, 0, 0])
        del opts["2"]
        with self.assertRaises(ValueError):
            replay(rows, data)

    @patch("normal_parts.mobile_copy.agreement", return_value=0.9)
    @patch("normal_parts.mobile_copy.candidates")
    def test_live_hull_and_prior(self, candidates, agreement):
        from normal_parts.mobile_copy import predict

        prior = np.zeros((100, 100), bool)
        mask = prior.copy()
        mask[10:30, 10:90] = True
        mask[50:70, 10:90] = True
        candidates.return_value = {
            k: (v, mask) for k, v in {"0": 200, "1": 70, "2": 4, "3": 0}.items()
        }
        limits = (0.8, {"0": 100, "1": 50, "2": 10, "3": 4})
        result = predict(None, None, None, None, limits, None, prior)
        self.assertTrue(result[40, 50])
        self.assertFalse(result[90, 90])
        agreement.return_value = 0.7
        self.assertIs(predict(None, None, None, None, limits, None, prior), prior)
