import unittest

import torch
from torch import nn

from normal_parts.shared_site_exchange import (
    describe,
    match,
    routes,
    surprise,
    unexpected,
)


class ExchangeTests(unittest.TestCase):
    def test_constant_context_at_border(self):
        x = torch.ones(5, 6, 64)
        torch.testing.assert_close(describe(x), torch.ones(5, 64, 12))

    def test_match_tracks_source_with_multiple_photos(self):
        bank = torch.tensor([[[1.0], [5.0], [10.0]], [[2.0], [6.0], [11.0]]])
        q = torch.tensor([[[11.0], [5.0], [1.0]]])
        fixed = torch.arange(3)[:, None]
        e, _ = match(bank, q, fixed)
        self.assertTrue(e.abs().sum() > 0)
        e, sites = match(bank, q, torch.tensor([[0, 2], [1, 0], [2, 0]]))
        torch.testing.assert_close(sites, torch.tensor([[2, 1, 0]]))
        self.assertFalse(e.any())

    def test_routes_recognize_distant_twins(self):
        train = torch.eye(9).repeat(17, 1, 1)
        train[:, 8] = train[:, 0]
        net, choices = routes(train, 42)
        self.assertEqual(choices["learned"][0, 1].item(), 8)
        self.assertNotIn(8, choices["near"][0].tolist())
        for row in choices.values():
            torch.testing.assert_close(row[:, 0], torch.arange(9))
            self.assertTrue(all(len(item.unique()) == len(item) for item in row))
        q = train[:1].clone()
        q[:, 0] = q[:, 2]
        self.assertGreater(surprise(net, q)[0, 0, 0], surprise(net, train)[0, 0, 0])

    def test_location_score_is_independent_of_batch(self):
        q = torch.eye(9).repeat(21, 1, 1) * 5
        q[0] = q[0].roll(1, 0)
        e = surprise(nn.Identity(), q)
        torch.testing.assert_close(e[:1], surprise(nn.Identity(), q[:1]))
        self.assertTrue((unexpected(e[:1], e[1:]) > 0).all())
        self.assertFalse(unexpected(e[1:], e[1:]).any())
