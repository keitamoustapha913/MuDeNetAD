import unittest
from dataclasses import fields
from unittest.mock import Mock

import numpy as np

from normal_parts import shared_surface_retry as retry
from normal_parts.shared_surface_extent import Inspector as Surface


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.loose = Mock(spec=retry.Loose)
        self.extent = Mock(spec=retry.Extent)
        self.check = retry.Check(self.loose, self.extent)
        self.a = np.arange(10) < 4
        self.b = np.arange(10) == 7
        self.loose.options.return_value = {
            "statistical": self.a,
            "neural": self.a,
            "joint": self.a,
        }
        self.extent.options.return_value = {"learned": self.b}

    def test_recover_disjoint_signals_when_empty(self):
        prior = np.zeros_like(self.a)
        out = self.check.options(None, prior)
        np.testing.assert_array_equal(out["joint"], self.a | self.b)
        self.assertFalse(prior.any())

    def test_consensus_refines_existing_mask(self):
        prior = self.a | self.b
        out = self.check.options(None, prior)
        self.assertIs(out["joint"], self.a)
        self.assertIs(out["retry"], prior)
        self.assertFalse(self.loose.options.call_args.args[1].any())
        self.extent.options.assert_not_called()

    def test_conflicting_detectors_preserve_prior(self):
        self.loose.options.return_value.update(neural=self.b, joint=self.a | self.b)
        out = self.check.options(None, self.a)
        self.assertIs(out["joint"], self.a)
        self.assertTrue(out["overlap"][7])

    def test_unrelated_or_exact_half_overlap_preserves_prior(self):
        for prior in (self.b, np.roll(self.a, 2)):
            self.assertIs(self.check.options(None, prior)["joint"], prior)

    def test_reuse_deployed_detectors(self):
        def shell(cls):
            if cls is Surface:
                return cls(None, self.extent)
            return cls(
                **{
                    f.name: shell(f.type)
                    if f.name in ("base", "previous")
                    else self.loose
                    if f.name == "loose"
                    else None
                    for f in fields(cls)
                    if f.init
                }
            )

        self.assertEqual(retry.Check.reuse(shell(retry.Previous)), self.check)
        self.assertIsNone(retry.Check.reuse(Surface(None, self.extent)))

    def test_skip_ineligible_models(self):
        base = Mock()
        base.predict.return_value = self.a
        self.assertIs(retry.Inspector(base, None).predict(None), self.a)
        base.predict.assert_called_once()
