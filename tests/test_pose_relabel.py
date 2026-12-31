from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from normal_parts import pose_relabel as rr


class TestRelabel(TestCase):
    def setUp(self):
        self.model = SimpleNamespace(inventory=(0, 1), sizes=[10, 20])
        self.rev = SimpleNamespace(model=self.model)
        self.support = SimpleNamespace(limits={s: 0.5 for s in rr.SEEDS})
        self.row = {s: [(0, 1), (1, 1)] for s in rr.SEEDS}
        self.inspect = patch.object(rr, "inspect").start()
        self.addCleanup(patch.stopall)
        self.set_scores([[0.5, 0.75], [0.2, 0.8]])
        self.check = rr.Relabel.fit(self.rev, self.support, [None], [self.row])

    def set_scores(self, first, second=None):
        self.inspect.return_value = [
            (s, self.row[s], np.array(a))
            for s, a in zip(rr.SEEDS, [first, second or first], strict=True)
        ]

    def test_per_type_healthy_gain(self):
        self.assertIsNone(self.check.propose(None, self.row))
        self.assertIsNotNone(self.check.propose(None, self.row, calibrated=False))
        self.set_scores([[0.8, 0.2], [0.75, 0.70]])
        pair = self.check.propose(None, self.row)
        for poses in pair.values():
            self.assertEqual(poses, [(0, 1), (0, 1)])

    def test_require_agreement_and_confidence(self):
        self.set_scores([[0.8, 0.2], [0.75, 0.70]], [[0.8, 0.2], [0.6, 0.7]])
        self.assertIsNone(self.check.propose(None, self.row))
        self.set_scores([[0.4, 0.2], [0.75, 0.70]])
        self.assertIsNone(self.check.propose(None, self.row))

    def test_no_incomplete_calibration(self):
        for row in ([(0, 1)], [(0, 1), (1, 0)], [(1, 1), (1, 1)]):
            rows = {s: row for s in rr.SEEDS}
            self.assertIsNone(rr.Relabel.fit(self.rev, self.support, [None], [rows]))
            self.assertIsNone(self.check.propose(None, rows))

    def test_preserve_prior(self):
        prior = np.eye(4, dtype=bool)
        self.inspect.reset_mock()
        self.assertIs(self.check.predict(None, self.row, prior, 42), prior)
        self.inspect.assert_not_called()
