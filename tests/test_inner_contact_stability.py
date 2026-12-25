import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.contact_confidence import Confidence
from normal_parts.inner_contact import ContactDetector, confident
from normal_parts.inner_contact_stability_results import run


class StabilityTests(unittest.TestCase):
    def test_requires_opposite_peaks(self):
        for scores in ((-1, 2), (-2, 1), (-1.5, -1.2), (1.2, 1.8), (-0.2, 2)):
            self.assertFalse(confident(scores))
        self.assertTrue(confident([-1.01, 1.01]))
        self.assertTrue(confident([1.01, -1.01]))

    def test_fallback_withholds_ambiguous_contact(self):
        empty = np.zeros((3, 3), bool)
        prior = Mock()
        prior.predict.return_value = empty
        detector = Mock()
        detector.locate.return_value = (np.zeros((3, 2)), np.zeros(3))
        model = Mock()
        masks = {"expected_track": ~empty}
        model.confidence = Confidence(np.array([1.0, 0.0]), -1.0)
        model.assess.side_effect = [
            (scores, masks, np.column_stack([scores, [-3, -3]]))
            for scores in ([2, -0.4], [-2, 2])
        ]
        subject = ContactDetector(prior, detector, model)
        self.assertIs(subject.predict(None), empty)
        self.assertTrue(subject.predict(None).all())

    def test_primary_predictions_and_refit_subsets(self):
        result = run(Path(__file__).resolve().parents[1])
        for seed, trials in result["trials"]["splicing_connectors"].items():
            primary = trials[seed]
            self.assertEqual(primary["zero"], primary["margin"])
            self.assertEqual(
                result["products"]["splicing_connectors"][seed],
                primary["margin"]["metrics"],
            )
            for study in trials.values():
                self.assertLessEqual(
                    study["margin"]["changes"].items(), study["zero"]["changes"].items()
                )
