import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.local_evidence import LocalEvidence, observation
from normal_parts.shared_inventory import SharedInventory


class LocalEvidenceTests(unittest.TestCase):
    def test_requires_joint_evidence_from_one_matching_component(self):
        evidence = LocalEvidence([(1, 120, 80), (1, 80, 120), (0, 110, 110)])
        self.assertTrue(evidence.explains((1, 120, 80)))
        self.assertFalse(evidence.explains((1, 100, 100)))
        self.assertTrue(evidence.explains((1, 100, 100), contextual=False))
        self.assertFalse(evidence.explains(None))
        self.assertFalse(LocalEvidence([]).explains((0, 1, 1)))

    def test_uses_hidden_prediction_and_excludes_spare(self):
        image = np.zeros((96, 96, 3), "uint8")
        points = np.float32([[30, 30, 4], [64, 64, 3], [40, 35, -2]])
        surface = Mock(local_limit=10)
        mobile = surface.mobile
        mobile.floor = 2
        mobile.locate.return_value = points
        mobile.completion.template = np.zeros((48, 48), "uint8")
        mobile.completion.measure.return_value = (
            np.array([[[1, 0], [1, 0]]]),
            np.array([[[1, 0], [0, 1]]]),
        )
        scores = np.zeros((2, 32, 32), "f")
        scores[1] = 1
        with patch("normal_parts.local_evidence.raw", return_value=scores) as raw:
            result = LocalEvidence.learn(surface, [image])
            np.testing.assert_array_equal(raw.call_args.args[2], points[:-1])
            self.assertEqual(result.references, [(1, 1024, 4096)])
            surface.local_limit = 1024
            self.assertIsNone(observation(surface, image))
            surface.local_limit = 10
            mobile.floor = 4
            self.assertIsNone(observation(surface, image))

    def test_only_final_local_alerts_with_relations_are_reviewed(self):
        model = object.__new__(SharedInventory)
        model.local_evidence = LocalEvidence([(0, 5, 6)])
        image = np.zeros((80, 80, 3), "uint8")
        mask = np.ones((80, 80), "f")
        model.primary = Mock(return_value=(mask, ["local_damage"]))
        with patch("normal_parts.local_evidence.observation", return_value=(0, 4, 6)):
            self.assertFalse(model.predict(image)[0].any())
            self.assertEqual(model.predict(image)[1], [])
            self.assertIs(model.predict(image, relations=False)[0], mask)
            model.primary.return_value = (mask, ["changed_finish"])
            self.assertIs(model.predict(image)[0], mask)
