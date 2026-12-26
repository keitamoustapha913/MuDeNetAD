import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from normal_parts.fragment_inspector import FragmentInspector
from normal_parts.fragment_search import example
from normal_parts.fragment_search_results import run


class FragmentTests(unittest.TestCase):
    def test_normal_examples_generate_targets(self):
        image = np.zeros((100, 100, 3), np.uint8)
        center = np.array([50, 50], dtype="f")
        y, x = np.ogrid[:100, :100]
        image[np.abs(np.hypot(y - 50, x - 50) - 10) < 3] = 240

        def draw(erase):
            return example(image, center, np.random.default_rng(42), erase)

        clean, empty = draw(False)
        altered, label = draw(True)
        self.assertFalse(empty.any())
        self.assertTrue((label > 0.5).any())
        self.assertTrue((altered[label > 0.5] != clean[label > 0.5]).any())
        np.testing.assert_array_equal(draw(True)[1], label)

    def test_fallback_preserves_existing_alarm(self):
        a = np.eye(10, dtype=bool)
        prior = SimpleNamespace(predict=lambda im: im)
        model = FragmentInspector(
            prior, SimpleNamespace(masks=lambda im: {"train_peak_1": a})
        )
        np.testing.assert_array_equal(model.predict(~a), ~a)
        np.testing.assert_array_equal(model.predict(a & ~a), a)

    def test_agreement_overrides_unrelated_alarm(self):
        a = np.eye(10, dtype=bool)
        model = FragmentInspector(
            SimpleNamespace(predict=lambda im: ~a),
            None,
            SimpleNamespace(masks=lambda im: {"grow9": a}),
            SimpleNamespace(masks=lambda im: {"1_9": im}),
        )
        np.testing.assert_array_equal(model.predict(a), a)
        np.testing.assert_array_equal(model.predict(~a), ~a)

    def test_both_fits_recover_misses(self):
        results = run(Path(__file__).resolve().parents[1])
        for seed, expected in (("42", 21), ("7", 18)):
            before = results[seed]["before"]
            after = results[seed]["selected"]
            self.assertEqual(before["clean"], after["clean"])
            self.assertEqual(before["logical_anomalies"], after["logical_anomalies"])
            self.assertEqual(after["structural_anomalies"]["misses"], expected)
            for name in ("dice", "mean"):
                self.assertGreater(
                    after["structural_anomalies"][name],
                    before["structural_anomalies"][name],
                )

    def test_verified_five_product_comparison(self):
        from normal_parts.fragment_progress import progress

        data = progress(Path(__file__).resolve().parents[1])
        self.assertEqual(data["shared"]["both_missed"], 83)
        for seed, misses in (("42", 94), ("7", 96)):
            self.assertEqual(data[seed]["passes"], 12)
            self.assertEqual(
                data[seed]["overall"]["structural_anomalies"]["misses"], misses
            )
