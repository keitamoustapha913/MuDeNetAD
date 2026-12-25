import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_composition as sc
from normal_parts.shared_composition_results import compare


class TestStandalone(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((8, 8, 12, 3), np.uint8)
        self.mask = np.ones((8, 12), bool)

    def test_context_priority(self):
        detector = Mock(radius=2)
        detector.locate.return_value = (np.ones((3, 2)), np.ones(3))
        context = Mock()
        context.predict.return_value = self.mask
        with (
            patch.object(sc, "learn_landmarks", return_value=detector),
            patch.object(sc.ContextRoute, "learn", return_value=(context, {})) as fit,
            patch.object(sc.OriginInventory, "learn") as other,
        ):
            model = sc.SharedComposition.learn(self.x, self.x, 7)
            self.assertTrue(fit.call_args.kwargs["refine_single"])
            self.assertEqual(fit.call_args.args[2]["train"].shape, (8, 3, 3))
            other.assert_not_called()
            self.assertIs(model.predict(self.x[0]), self.mask)

    def test_abstain_without_evidence(self):
        with (
            patch.object(sc, "learn_landmarks", return_value=None),
            patch.object(sc.OriginInventory, "learn", return_value=(None, {})),
            patch.object(sc.DualInventory, "learn", return_value=None),
            self.assertRaisesRegex(ValueError, "No supported"),
        ):
            sc.SharedComposition.learn(self.x, self.x, 42)

    def test_full_coverage(self):
        images = {
            "good/1": [0, 0, 1],
            "logical_anomalies/1": [8, 7, 9],
            "structural_anomalies/1": [4, 0, 0],
        }
        logical = {"good/1": [0, 0, 0], "logical_anomalies/1": [8, 7, 9]}
        data = {"route": "material", "images": images}
        report = compare(data, images, logical)
        self.assertEqual(report["changed"], ["good/1"])
        self.assertEqual(report["clean"], 1)
        self.assertEqual(report["structural_anomalies"]["misses"], 1)
        with self.assertRaises(ValueError):
            compare(data, logical, logical)
        with self.assertRaises(ValueError):
            compare(data, images, {})
        with self.assertRaises(ValueError):
            compare(data, images, logical | {"good/1": [0, 1, 1]})

    def test_vacancy_only_fills_empty_material_masks(self):
        model = Mock()
        detector = sc.SharedComposition("material", model)
        model.predict.return_value = self.mask
        with patch.object(sc, "vacancy_mask", return_value=self.mask) as vacancy:
            self.assertIs(detector.predict(self.x[0]), self.mask)
            vacancy.assert_not_called()
            model.predict.return_value = ~self.mask
            self.assertIs(detector.predict(self.x[0]), self.mask)
            vacancy.assert_called_once()
            vacancy.return_value = None
            self.assertFalse(detector.predict(self.x[0]).any())
