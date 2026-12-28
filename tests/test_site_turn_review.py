import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_inventory import Inventory
from normal_parts.site_turn_review import TurnReview, confirmed, eligible


class TurnReviewTest(unittest.TestCase):
    def setUp(self):
        self.prior = np.eye(7, dtype=bool)
        self.blank = np.zeros_like(self.prior)
        self.masks = {
            "matched": self.blank,
            "missing": self.prior,
            "envelope": self.prior,
            "union": self.prior,
            "turns": self.prior,
            "recount": self.prior,
        }

    def test_require_three_confirmations_and_check_last_for_surplus(self):
        self.assertTrue(confirmed([2, 0, 2, 2]))
        self.assertFalse(confirmed([2, 2, 0, 0]))
        self.assertFalse(confirmed([2, 2, 2, 3]))

    def test_preserve_competing_and_revised_warnings(self):
        self.assertTrue(eligible(self.masks, self.prior))
        for key in ("matched", "envelope", "turns", "union"):
            change = self.prior if key == "matched" else self.blank
            self.assertFalse(eligible({**self.masks, key: change}, self.prior))
        self.assertFalse(eligible(self.masks, ~self.prior))
        self.assertFalse(eligible(self.masks, self.blank))

    def test_profile_can_veto_whole_template(self):
        review = TurnReview(Mock())
        image = np.zeros((8, 10, 3), "B")
        with (
            patch("normal_parts.site_turn_review.directions", return_value=[(), ()]),
            patch(
                "normal_parts.site_turn_review.compare",
                side_effect=[3, 2, 2, 0, 0, 2, 2, 3],
            ),
        ):
            self.assertEqual(
                list(review.counts(image, [(None, None, None)] * 4)), [3, 0, 2, 3]
            )

    def test_reuse_inventory_measurements_and_preserve_later_edits(self):
        model = Mock()

        def options(image, *, turns, records):
            self.assertTrue(turns)
            records.extend(range(4))
            return self.masks

        model.options.side_effect = options
        model.select.return_value = self.prior
        review = TurnReview(Mock())
        detector = Inventory(model, turn_review=review)
        image = np.zeros((7, 7, 3), "B")
        with patch.object(review, "counts", return_value=[2] * 4) as counts:
            self.assertFalse(detector.predict(image).any())
            counts.assert_called_once_with(image, [0, 1, 2, 3])
            model.options.assert_called_once()
            detector.surface_loss = Mock()
            changed = np.roll(self.prior, 1, axis=0)
            detector.surface_loss.predict.return_value = changed
            self.assertIs(detector.predict(image), changed)
            self.assertEqual(counts.call_count, 1)

    def test_mobile_views_available_without_secondary_counter(self):
        from normal_parts.site_mobile_material import MobileInventory

        compact = Mock(boundary=np.ones_like(self.blank))
        compact.options.return_value = {"matched": self.blank}
        span = Mock()
        span.options.return_value = [self.prior, self.blank, self.prior, self.blank]
        mobile = MobileInventory(compact, span)
        image = np.zeros((7, 7, 3), "B")
        records = []
        with (
            patch(
                "normal_parts.site_span_count.views",
                return_value=[(None, j) for j in range(4)],
            ),
            patch.object(mobile, "length_mask", return_value=self.prior),
        ):
            masks = mobile.options(image, turns=True, records=records)
        self.assertEqual(records, [0, 1, 2, 3])
        self.assertTrue(masks["turns"].any())
