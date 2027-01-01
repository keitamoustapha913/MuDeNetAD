import unittest

import torch

from normal_parts.shared_pairs import Pairs, appearance, learn_pairs, weights
from normal_parts.shared_pairs_probe import substitute
from normal_parts.shared_totals import blocks


class PairTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.rand(20, 1024, 5, generator=torch.Generator().manual_seed(7))

    def test_context_does_not_read_target(self):
        model = Pairs(self.x)
        q = appearance(self.x[:3])
        pair, other = model.attention(q)
        self.assertFalse((model.source == torch.arange(16)).any())
        q[:, 4] = 0
        new_pair, new_other = model.attention(q)
        torch.testing.assert_close(pair[4], new_pair[4])
        torch.testing.assert_close(other[4], new_other[4], atol=2e-6, rtol=1e-4)

    def test_selection(self):
        x = torch.randn(100, 16, 5, generator=torch.Generator().manual_seed(10))
        x[:, 4] = x[:, 1]
        source, trust = learn_pairs(x)
        self.assertEqual(source[4], 1)
        self.assertGreater(trust[4], 0.1)

    def test_no_self_match(self):
        d = torch.zeros(2, 20, 20)
        d.diagonal(dim1=1, dim2=2).fill_(torch.inf)
        w = weights(d)
        self.assertEqual(w.diagonal(dim1=1, dim2=2).sum(), 0)
        torch.testing.assert_close(w.sum(-1), torch.ones(2, 20))

    def test_exchanges(self):
        index = torch.arange(len(self.x))
        swapped, _ = substitute(self.x, True)
        torch.testing.assert_close(swapped.sum(1), self.x.sum(1))
        changed, idx = substitute(self.x, False)
        torch.testing.assert_close(
            blocks(changed)[index, idx], blocks(self.x)[index.roll(1), idx]
        )
        self.assertEqual(
            int((blocks(changed) != blocks(self.x)).any(-1).any(-1).sum()), len(index)
        )

    def test_log_loss(self):
        from normal_parts.shared_lift import Likelihood

        p = self.x.softmax(-1)
        model = Likelihood(p)
        model.trust.zero_()
        v = model.evidence(p[:4])
        torch.testing.assert_close(v[:, :, 2], torch.zeros_like(v[:, :, 2]))
        model.calibrate(p[:6])
        self.assertTrue(torch.isfinite(model.fields(p[6:])).all())

    def test_replay(self):
        from normal_parts.shared_pairs_report import data, fallback, scores

        for seed in (42, 7):
            rows, old, diag = data(seed)
            for _, loss in diag.values():
                self.assertLess(loss[1], loss[0])
                self.assertLess(loss[1], loss[2])

            def logical(r, k):
                return scores(r, k)["all"]["logical_anomalies"]

            self.assertGreater(
                logical(rows, "paired")["pooled"], logical(rows, "site")["pooled"]
            )
            self.assertGreater(
                logical(fallback(rows, old, "other"), "review")["overlap"],
                logical(old, "intact_support1")["overlap"],
            )

    def test_batch_control_is_isolated(self):
        model = Pairs(self.x)
        fields = model.fields(self.x[:6])
        one = model.fields(self.x[:1])
        torch.testing.assert_close(
            fields[0, [0, 1, 3, 4]], one[0, [0, 1, 3, 4]], atol=2e-6, rtol=1e-4
        )

    def test_calibration_split(self):
        from normal_parts.shared_lift import Likelihood

        p = self.x.softmax(-1)
        model = Likelihood(p)
        valid = p[:6].clone()
        model.calibrate(valid)
        original = model.mean.clone()
        valid[1::2] = valid[1::2].flip(-1)
        model.calibrate(valid)
        torch.testing.assert_close(model.mean, original)
        torch.testing.assert_close(
            model.rule.high, model.fields(valid[1::2]).amax((0, 2, 3))
        )

    def test_archived_substitutions(self):
        from normal_parts.shared_lift_report import controls

        for seed in (42, 7):
            _, changed = controls(seed)
            self.assertEqual(changed["site"], [0, 0, 0])
            self.assertGreater(changed["paired"][2], 200)

    def test_matched_likelihood(self):
        from normal_parts.shared_lift_report import read, scores

        for seed in (42, 7):
            rows, _, probe = read(seed)
            base = scores(rows, "site_log")["products"]
            paired = scores(rows, "pair_log")["products"]
            self.assertEqual(len(base), 5)
            self.assertEqual(probe[0, 0], 0)
            for p in base:
                self.assertGreater(
                    paired[p]["logical_anomalies"]["pooled"],
                    base[p]["logical_anomalies"]["pooled"],
                )
