import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.ring_revision import RevisionInspector
from normal_parts.ring_revision_results import evaluate


class TestRevision(unittest.TestCase):
    def test_require_material(self):
        old = Mock(route="mobile")
        inspector = RevisionInspector(old, None, None)
        self.assertIs(inspector.predict(None), old.predict.return_value)

    def test_floor_and_size(self):
        old = Mock(route="material")
        small = np.array([[True, False], [False, False]])
        old.predict.return_value = small
        large = np.ones_like(small)
        with (
            patch("normal_parts.ring_revision.train_models"),
            patch.object(
                RevisionInspector, "propose", return_value=(5, large)
            ) as propose,
        ):
            inspector = RevisionInspector(old, None, [None])
            self.assertIs(inspector.predict(None), small)
            propose.return_value = (6, np.eye(2, dtype=bool))
            self.assertIs(inspector.predict(None), small)
            propose.return_value = (6, large)
            self.assertIs(inspector.predict(None), large)
            old.predict.return_value = np.zeros_like(small)
            self.assertFalse(inspector.predict(None).any())

    def test_replay(self):
        rows = {"a": {"photo": [7, 0, 2]}}
        data = {"a": {"images": {"photo": [7, {"24min": [5, 6]}]}}}
        changed = evaluate(rows, data, {"a": "material"}, True, 2)
        self.assertEqual(changed["a"]["photo"], [7, 5, 6])
        self.assertEqual(rows["a"]["photo"], [7, 0, 2])
        self.assertEqual(evaluate(rows, data, {"a": "mobile"}, True, 2), rows)
        data["a"]["images"]["photo"][0] = 8
        with self.assertRaises(ValueError):
            evaluate(rows, data, {"a": "material"}, True, 2)
