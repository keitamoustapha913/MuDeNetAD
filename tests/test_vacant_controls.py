import unittest
from unittest.mock import Mock

import numpy as np

from vacancy_inspector import VacancyInspector
from vacant_controls_audit import compare


class ControlTest(unittest.TestCase):
    def test_skip_products_without_mobile_inventory(self):
        image = np.zeros((8, 8, 3), "B")
        prior = np.eye(8, dtype=bool)
        inspector = Mock()
        inspector.predict.return_value = prior
        self.assertIs(VacancyInspector(inspector, None).predict(image), prior)
        review = Mock()
        result = VacancyInspector(inspector, review).predict(image)
        review.predict.assert_called_once_with(image, prior)
        self.assertIs(result, review.predict.return_value)

    def test_compare_on_same_records(self):
        lines = [
            "a good/1 0 0 0 0 0",
            "a logical_anomalies/2 4 3 6 3 6",
            "a structural_anomalies/3 5 4 4 4 4",
        ]
        row = {k: [4, 3, 6] for k in ("region", "inside", "exclude", "both")}
        key = "logical_anomalies/2"
        products = {"a": [12, [], {"42": {key: row}}]}
        variants = {
            k: [4, 3, 6] for k in ("42", "7", "either", "agreement", "labels", "bright")
        }
        variants["labels"] = [4, 3, 4]
        result = compare(products, {key: variants}, 42, lines)
        self.assertEqual(result["labels"][0], [0, 0, 1])
        self.assertEqual(row["both"], [4, 3, 6])
        with self.assertRaises(ValueError):
            compare(products, {}, 42, lines)
        variants["42"] = [4, 3, 4]
        with self.assertRaises(ValueError):
            compare(products, {key: variants}, 42, lines)
