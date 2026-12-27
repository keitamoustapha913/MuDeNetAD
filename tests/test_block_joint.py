import unittest

import numpy as np

from normal_parts.bag_flow_results import summarize
from normal_parts.block_joint import diagnose, joint, replay
from normal_parts.extent_mass_results import read


class JointTest(unittest.TestCase):
    def test_scale_and_independence(self):
        a = np.array([1.0, 2.0, 3.0, 5.0, 9.0])
        b = np.array([3.0, 2.0, 4.0, 8.0, 1.0])
        x = joint(a, b, 3)
        b[-1] = 1e8
        y = joint(a * 100, b, 3)
        for k in ("sum", "either", "both"):
            np.testing.assert_allclose(x[k][:-1], y[k][:-1], atol=1e-10)
        with self.assertRaises(ValueError):
            joint(a, b, 1)

    def test_repeat(self):
        d = replay(read("block_joint"), read("block_alarm"))
        self.assertEqual(len(list(summarize(d))), 50)
        for name, record in read("block_joint").items():
            for seed in ("42", "7"):
                k = "all" + seed
                for rule in ("inventory", "either"):
                    misses, rejected, proposal, bound = diagnose(record, k, rule)
                    row = d[name][k + "_" + rule]
                    self.assertEqual(
                        misses + rejected, row["metrics"]["logical_anomalies"]["misses"]
                    )
                    self.assertAlmostEqual(proposal, row["proposal"])
                    self.assertLessEqual(proposal, bound)
