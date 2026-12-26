from unittest import TestCase

import numpy as np
import torch

from normal_parts.opening_scan import discover, openings, sample, train_net


class OpeningTests(TestCase):
    def test_extracts_only_enclosed_dark_areas(self):
        image = np.zeros((120, 120, 3), np.uint8)
        image[20:40, 30:50] = 200
        image[25:35, 35:45] = 20
        regions = list(openings(image, 100))
        self.assertEqual(len(regions), 1)
        center, area, mask, offset = regions[0]
        np.testing.assert_array_equal(center, [39.5, 29.5])
        self.assertEqual(area, 100)
        self.assertTrue(mask.all())
        self.assertEqual(offset, (35, 25))

    def test_discards_blank_training_sets(self):
        self.assertIsNone(discover([np.zeros((128, 128, 3), np.uint8)] * 4))

    def test_synthetic_fill_alignment_and_fit(self):
        image = np.zeros((128, 128, 3), np.uint8)
        image[20:60, 30:75] = 210
        image[30:44, 42:57] = 5
        images = [image] * 4
        entries = discover(images)
        self.assertEqual(len(entries), 4)
        x, m = sample(images, entries[0], np.random.default_rng(42), True)
        y, empty = sample(images, entries[0], np.random.default_rng(42), False)
        self.assertFalse(empty.any())
        self.assertGreater(m.sum(), 100)
        self.assertGreater(x[m > 0.9].mean(), y[m > 0.9].mean())
        with torch.random.fork_rng(devices=[]):
            model = train_net(images, entries, 7, 1)
        self.assertTrue(np.isfinite(model.raw(image)).all())

    def test_evidence_measures_the_interior(self):
        from normal_parts.opening_evidence import evidence

        image = np.zeros((80, 80), dtype=np.uint8)
        image[20:60, 20:60] = 220
        mask = np.zeros_like(image)
        mask[19:61, 19:61] = 1
        np.testing.assert_allclose(evidence(image, mask), [220, 0, 0])

    def test_fallback_cannot_override_or_enlarge(self):
        from normal_parts.opening_results import replay

        old = {"a": [10, 0, 2], "b": [10, 0, 0]}
        stage = {
            "images": {k: [10, {"raw": [6, 8], "detail_max": [4, 5]}] for k in old}
        }
        self.assertEqual(
            replay(old, stage, "detail_max"), {"a": old["a"], "b": [10, 4, 5]}
        )
        stage["images"]["b"][1]["detail_max"] = [7, 7]
        with self.assertRaises(ValueError):
            replay(old, stage, "detail_max")

    def test_mobile_fallback_preserves_an_existing_warning(self):
        from unittest.mock import Mock

        from normal_parts.opening_inspector import OpeningInspector

        prior, opening = Mock(), Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        detector = OpeningInspector(prior, opening)
        self.assertIs(detector.predict(None), mask)
        opening.masks.assert_not_called()
        prior.predict.return_value = np.zeros_like(mask)
        opening.masks.return_value = {"raw": ~mask, "majority_max": mask}
        self.assertIs(detector.predict(None), mask)

    def test_conditional_limit_depends_on_opening_size(self):
        from normal_parts.opening_calibration import ConditionalOpening

        model = ConditionalOpening(None, np.zeros(3), [30, 60])
        model.limits.update(train=[0.99, 0.9], val=[0.93, 0.6])
        part = np.eye(3, dtype=bool)
        model.proposals = lambda image: [(0.8, True, part), (0.96, False, ~part)]
        out = model.masks(None)
        self.assertEqual(set(out), {"val_size", "val_all"})
        np.testing.assert_array_equal(out["val_size"], part)
        np.testing.assert_array_equal(out["val_all"], ~part)
