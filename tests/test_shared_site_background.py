import unittest

import numpy as np
import torch

from normal_parts.shared_site_edits import edit_detail, edits
from normal_parts.shared_site_edits_report import vacancy_audit


class SiteBackgroundTest(unittest.TestCase):
    def test_only_edited_pixels_change(self):
        x = torch.tensor([[[0.0, 0.2, 1.0, 0.0]]])
        other = torch.tensor([[[0.0, 0.0, 1.0, 0.3]]])
        remove = torch.tensor([[[1.0, 0.5, 0.0, 0.0]]])
        detail = torch.ones(1, 4, 1, 4)
        donor = -2 * detail

        def compare(mode, expected):
            values = edit_detail(detail, donor, x, other, remove, mode)
            for value, row in zip(values, expected, strict=True):
                torch.testing.assert_close(
                    value, torch.tensor(row, dtype=torch.float).expand_as(value)
                )

        blank = [0, 0, 0, 0]
        vacancy = [1, 0, 0, 1]
        overlay = [-2] * 4
        cut = [0, 0.5, 1, 1]
        local = [1, 0.5, 1, 1]
        compare("none", [blank, overlay, cut])
        compare("vacancy", [vacancy, overlay, cut])
        compare("cut", [blank, overlay, local])
        compare("both", [vacancy, overlay, local])
        compare("all", [vacancy, [1, 1, -2, -2], local])

    def test_same_silhouette_and_target(self):
        bank = torch.ones(5, 5, 32, 32)
        bank[:, 0, :8] = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x, kind, truth = edits(bank, 128)
            torch.manual_seed(7)
            y, labels, target = edits(bank, 128, preserve="all")
        torch.testing.assert_close(x[:, 0], y[:, 0])
        torch.testing.assert_close(kind, labels)
        torch.testing.assert_close(truth, target)
        self.assertTrue((y[:, :, 0:8][:, 1:] == 1).all())

    def test_vacancy_audit_detects_background_shortcut(self):
        class BlankOnly(torch.nn.Module):
            def forward(self, x):
                scores = torch.zeros(len(x), 4)
                scores[:, 1] = 1 - x.abs().flatten(1).sum(1)
                return scores, x[:, 0]

        bank = np.ones((5, 5, 8, 8), "f")
        bank[2:, 0, :4] = 0
        self.assertEqual(vacancy_audit(BlankOnly(), bank, np.zeros(3)), (5, 5, 2))
