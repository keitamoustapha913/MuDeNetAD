import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.independent_results import joint
from normal_parts.independent_warning import IndependentWarning
from normal_parts.proposal_bound import counts


class IndependentTest(unittest.TestCase):
    def test_keep_separate_and_allow_inventory_repair(self):
        prior = Mock()
        stage = Mock()
        guard = IndependentWarning(prior, stage, 10)
        stage.joint.composition.model.detector.locate.return_value = ([1, 2], None)
        stage.validator.measure.return_value = 12, [1]
        tip = np.array([[False, True, True]])
        old = np.array([[True, False, False]])
        stage.tip.masks.return_value = {"hull": tip}
        prior.predict.return_value = old
        stage.joint.composition.predict.return_value = tip
        self.assertIs(guard.predict(None), old)
        self.assertTrue(guard.changed)
        stage.joint.composition.predict.return_value = old
        self.assertIs(guard.predict(None), tip)
        self.assertFalse(guard.changed)
        prior.predict.return_value = old & False
        self.assertIs(guard.predict(None), tip)

    def test_joint_roundtrip(self):
        rng = np.random.default_rng(42)
        masks = rng.random((12, 32, 49)) < 0.25
        truth = rng.random((32, 49)) < 0.1
        t, h, p = counts(joint(masks, truth))
        self.assertEqual(t, truth.sum())
        np.testing.assert_array_equal(h, (masks & truth).sum((1, 2)))
        np.testing.assert_array_equal(p, masks.sum((1, 2)))
