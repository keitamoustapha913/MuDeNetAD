import unittest

import torch

from normal_parts.shared_windows import Window, Windows, local
from normal_parts.shared_windows_report import review


class TestWindows(unittest.TestCase):
    def test_constant_even_at_border(self):
        x = torch.ones(5, 1024, 3)
        torch.testing.assert_close(local(x, 11), torch.ones(1024, 5, 3))
        model = Windows(x, x)
        self.assertEqual(model.predict(x[0], (55, 64)), {})

    def test_break_relationship_with_same_marginal_error(self):
        a = torch.linspace(-1, 1, 20)
        pairs = torch.stack([a, a], 1)[:, None].expand(-1, 1024, -1)
        model = Window(pairs, 1)
        probes = torch.tensor([[1.0, 1.0], [1.0, -1.0]])[:, None].expand(-1, 1024, -1)
        errors = model.errors(probes)
        torch.testing.assert_close(errors[0, 0], errors[1, 0])
        self.assertGreater(float(errors[1, 1, 0]), 3 * float(errors[0, 1, 0]))

    def test_one_photo(self):
        g = torch.Generator().manual_seed(7)
        x = torch.randn(26, 1024, 4, generator=g).softmax(-1)
        model = Windows(x[:16], x[16:24])
        torch.testing.assert_close(model.fields(x[24:25])[0], model.fields(x[24:])[0])

    def test_only_empty(self):
        base = {"a": {"x": [10, 0, 4], "y": [4, 0, 0]}}
        rows = {"a": {"x": [10, {"joint": [3, 3]}], "y": [4, {"joint": [2, 2]}]}}
        out = review(base, rows, "joint")
        self.assertEqual(out["a"], {"x": [10, 0, 4], "y": [4, 2, 2]})

    def test_recorded_priority(self):
        from normal_parts.shared_windows_report import read, report, summary

        for seed, hits, alarms in ((42, 296, 42), (7, 309, 52)):
            base, rows = read(seed)
            revised = review(base, rows, "medium", first=True)
            self.assertEqual(sum(map(len, revised.values())), 1568)
            self.assertEqual(summary(report(revised)["all"])[4:], [hits, alarms])
