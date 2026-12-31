import unittest

import numpy as np

from normal_parts import surface_film as film


class FilmTests(unittest.TestCase):
    def test_synthetic_layer_preserves_uncovered_pixels(self):
        image = np.full((80, 80, 3), 40, "B")
        changed, target = film.overlay(image, None, np.random.default_rng(42))
        self.assertTrue(target.any())
        self.assertTrue((target == 0).any())
        self.assertGreater(changed[target > 0].mean(), changed[target == 0].mean())
        self.assertTrue((image == 40).all())

    def test_control_reproducibility(self):
        image = np.full((185, 201, 3), 70, "B")
        region = np.ones(image.shape[:2], bool)
        a, b = [next(film.controls([image], region)) for _ in range(2)]
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertTrue(a[1].any())
        self.assertTrue((image == 70).all())

    def test_calibration_and_connected_support(self):
        clean = np.zeros((48, 48), "f")
        response = clean.copy()
        response[1:12, 3:20] = 3
        response[30:, 30:] = 1
        target = response == 3
        limits, quality = film.calibrate([clean], [(response, target)])
        self.assertEqual(quality.max(), 1)
        layer = film.layers(response)[0]
        self.assertFalse(
            film.localize(response, layer, layer.max(), target.shape).any()
        )
        np.testing.assert_array_equal(
            film.localize(response, layer, limits[0], target.shape), target
        )

    def test_negative_peak_does_not_select_background(self):
        field = np.full((12, 14), -1, "f")
        self.assertFalse(film.localize(field, field, -2, (24, 28)).any())

    def test_prior_and_disjoint_proposals_are_preserved(self):
        clean = np.zeros((8, 8), bool)
        a = clean.copy()
        a[:3] = True
        b = clean.copy()
        b[4:] = True
        self.assertIs(film.consensus([], None, a), a)
        models = [lambda im: a, lambda im: b]
        self.assertIs(film.consensus(models, None, clean), clean)
        b[2] = True
        np.testing.assert_array_equal(film.consensus(models, None, clean), a | b)

    def test_verifier_without_normal_support(self):
        region = np.ones((32, 32), bool)
        response = np.full((16, 16), -20, "f")
        self.assertIsNone(film.verifier([response], [(response, region)], region, 42))

    def test_seeded_verification_preserves_rng(self):
        import torch

        region = np.ones((64, 64), bool)
        clean = np.full((32, 32), -1, "f")
        altered = clean.copy()
        altered[6:24, 6:24] = 3
        target = np.repeat(np.repeat(altered > 0, 2, axis=0), 2, axis=1)
        state = torch.get_rng_state()
        rule = film.decision([clean], [(altered, target)], region, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(rule(clean).any())
        np.testing.assert_array_equal(rule(altered), target)

    def test_replay_fills_only_empty_masks_and_checks_counts(self):
        from unittest.mock import patch

        from normal_parts import live_composition_check as audit

        base = {"collection": {"item": (4, [[0, 0]]), "old": (1, [[1, 2]])}}
        records = {"collection": {"item": [4, 3, 7], "old": [1, 1, 1]}}
        with patch.object(audit, "read", return_value=records):
            result = audit.overlay_rows(base)["collection"]
            self.assertEqual(result["item"][1][-1], [3, 7])
            self.assertEqual(result["old"][1][-1], [1, 2])
            records["collection"]["item"] = [4, 5, 7]
            with self.assertRaises(ValueError):
                audit.overlay_rows(base)

    def test_paired_transfer_keeps_misses_in_denominator(self):
        from normal_parts.surface_film_check import transfer

        image = np.zeros((80, 100, 3), "B")
        region = np.ones(image.shape[:2], bool)

        def model(im, *, verify_location=True):
            return np.zeros_like(region) if verify_location else region

        rows = transfer([image], region, [model, model])
        n, h, a = rows["raw"][0]
        self.assertGreater(n, 0)
        self.assertEqual(h, n)
        self.assertEqual(a, region.size)
        self.assertEqual(rows["verified"], [[n, 0, 0]])
