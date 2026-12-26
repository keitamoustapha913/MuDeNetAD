from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.trim_inspector import TrimInspector
from normal_parts.trim_progress import combine


class TrimTests(TestCase):
    def test_inventory_safeguard_and_independent_changes(self):
        image = np.zeros((100, 100, 3), np.uint8)
        prior = Mock(route="mobile")
        old = np.zeros(image.shape[:2], bool)
        old[30:60, 30:60] = True
        grown = old.copy()
        grown[30:60, 60:63] = True
        trimmed = old.copy()
        trimmed[30:32, :] = False
        prior.predict.return_value = old
        inventory = Mock()
        inspector = TrimInspector(prior, None, inventory, Mock())
        with (
            patch("normal_parts.trim_inspector.refine", return_value=grown),
            patch(
                "normal_parts.trim_inspector.proposals", return_value={0.75: trimmed}
            ) as model,
        ):
            inventory.predict.return_value = old
            np.testing.assert_array_equal(inspector.predict(image), grown)
            model.assert_not_called()
            inventory.predict.return_value = np.zeros_like(old)
            np.testing.assert_array_equal(
                inspector.predict(image), trimmed | (grown & ~old)
            )
            prior.route = "context"
            self.assertIs(inspector.predict(image), old)
            model.assert_called_once()

    def test_disjoint_pixel_accounting(self):
        old = {"k": [10, 5, 8]}
        extra = {"k": [10, 7, 11]}
        trim = {"k": [10, 4, 6]}
        self.assertEqual(combine(old, extra, trim, old), extra)
        self.assertEqual(
            combine(old, extra, trim, {"k": [10, 0, 0]}), {"k": [10, 6, 9]}
        )
        with self.assertRaises(ValueError):
            combine(old, extra, {"k": [10, 1, 7]}, old)
