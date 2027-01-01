import unittest
from unittest.mock import Mock

import numpy as np

from context_complete_cells import CompleteCells
from context_complete_cells_audit import checked


class CompleteTest(unittest.TestCase):
    def setUp(self):
        self.inspector = CompleteCells.__new__(CompleteCells)
        self.inspector.shape = (8, 8)
        self.inspector.seed = 42
        self.image = np.zeros((8, 8, 3), np.uint8)
        self.mask = np.eye(16, dtype=bool)
        self.empty = np.zeros_like(self.mask)
        for key in ("brightness", "color", "cells", "direction", "absence"):
            part = Mock()
            setattr(self.inspector, key, part)
            part.predict.return_value = self.empty
            part.outlines.return_value = (self.mask, self.empty, self.mask)

    def test_priority(self):
        model = self.inspector
        model.cells.predict.return_value = self.mask
        model.color.outlines.return_value = (self.empty, self.mask, self.empty)
        model.brightness.predict.return_value = self.mask
        self.assertEqual(model.inspect(self.image, self.mask.shape)[0], "brightness")
        model.color.outlines.assert_not_called()
        model.brightness.predict.return_value = self.empty
        self.assertEqual(model.inspect(self.image, self.mask.shape)[0], "color")
        model.cells.predict.assert_not_called()

    def test_recovery(self):
        model = self.inspector
        model.absence.predict.return_value = self.mask
        model.direction.predict.return_value = self.mask
        self.assertEqual(model.inspect(self.image, self.mask.shape)[0], "direction")
        model.absence.predict.assert_not_called()
        model.direction.predict.return_value = self.empty
        self.assertEqual(model.inspect(self.image, self.mask.shape)[0], "absence")
        model.absence.predict.return_value = self.empty
        self.assertFalse(model.predict(self.image, self.mask.shape).any())

    def test_geometry(self):
        with self.assertRaises(ValueError):
            self.inspector.predict(self.image[:4], self.mask.shape)
        with self.assertRaises(ValueError):
            CompleteCells(None, None, 42, 42)

    def test_record_validation(self):
        truth = {"a": 20}
        rows = {"a": ["color", [20, 5, 10]]}
        self.assertEqual(checked(rows, truth), {"a": [20, 5, 10]})
        for invalid in (
            {},
            {"a": ["clear", [20, 0, 2]]},
            {"a": ["unknown", [20, 0, 2]]},
            {"a": ["cells", [20, 3, 2]]},
        ):
            with self.assertRaises(ValueError):
                checked(invalid, truth)
        with self.assertRaises(ValueError):
            checked(rows, truth, {"a": [20, 6, 10]})

    def test_persistent_misses(self):
        from context_complete_cells_errors import compare

        key = "structural_anomalies/000"
        a = {key: ["clear", [20, 0, 0]]}
        b = {key: ["cells", [20, 7, 10]]}
        self.assertEqual(compare([a, b]), [(16, 20, 1, key, ["clear", "cells"])])
        with self.assertRaises(ValueError):
            compare([a, {}])
        with self.assertRaises(ValueError):
            compare([a, {key: ["clear", [21, 0, 0]]}])
