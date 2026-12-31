import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_lengths as live


class LiveLengths(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((16, 32, 3), np.uint8)
        self.mask = np.zeros((16, 32), bool)
        self.model = live.Lengths(7, None, None, None, None)

    def test_requires_recurring_lengths(self):
        with (
            patch.object(live.length_completion, "discover_sizes", return_value=None),
            patch.object(live.length_completion, "fit_normal") as fit,
        ):
            self.assertIsNone(live.Lengths.fit(self.image[None], self.image[None], 7))
            fit.assert_not_called()

    def test_stops_after_first_nonempty_completion(self):
        self.model.completion = self.model.recovery = ()
        result = ~self.mask
        with (
            patch.object(self.model, "complete", return_value=result),
            patch.object(self.model, "recover") as recover,
        ):
            self.assertIs(self.model.predict(self.image, self.mask), result)
            recover.assert_not_called()

    def test_alignment_requires_confidence_and_larger_area(self):
        proposal = np.zeros_like(self.mask)
        proposal[:3] = True
        self.mask[:2] = True
        evaluator = Mock(return_value={"7": ([0.9, 0.9, 0.6], proposal)})
        self.model.alignment = (evaluator, {"7": [0.5] * 3}, {})
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)
        proposal[3, 0] = True
        self.assertIs(self.model.predict(self.image, self.mask), proposal)
        evaluator.return_value = {"7": ([1, 1, 0.5], proposal)}
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)

    def test_continuity_preserves_existing_mask(self):
        evaluate = Mock()
        self.model.continuity = (evaluate, [0, 1], None, None, None, None, None)
        self.mask[0, 0] = True
        self.assertIs(self.model.predict(self.image, self.mask), self.mask)
        evaluate.assert_not_called()
