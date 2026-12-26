import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.proposal_diffusion import ProposalDiffusion, diffuse


class BoundaryTests(unittest.TestCase):
    def test_strong_edge_between_seeds(self):
        image = np.zeros((24, 32, 3), np.uint8)
        image[:, :19] = 180
        x = np.indices(image.shape[:2])[1]
        a, b = x < 10, x < 24
        out = diffuse(image, a, b)
        np.testing.assert_array_equal(out, x < 19)
        np.testing.assert_array_equal(out, diffuse(image, b, a))

    def test_identical_and_empty(self):
        image = np.zeros((20, 24, 3), np.uint8)
        for flag in (True, False):
            a = np.full(image.shape[:2], flag)
            np.testing.assert_array_equal(diffuse(image, a, a), a)

    def test_calibration_and_multiple_matches(self):
        image = np.zeros((30, 30, 3), np.uint8)
        x = np.indices(image.shape[:2])[1]
        a, b, c = x < 10, x > 20, x == 15
        matcher = SimpleNamespace(
            limit=0.1,
            train_limit=0.2,
            proposals=lambda im: [(0.3, a, a), (0.4, b, b), (0.2, c, c)],
        )
        stage = ProposalDiffusion(SimpleNamespace(matcher=matcher, limits={}))
        for result in stage.masks(image).values():
            np.testing.assert_array_equal(result, a | b)

    def test_partial_support_uses_surroundings(self):
        from normal_parts.proposal_diffusion import supported

        image = np.zeros((80, 80, 3), np.uint8)
        d = np.zeros(image.shape[:2], bool)
        d[20:60, 20:60] = True
        a = d.copy()
        a[30:] = False
        image[a] = 150
        self.assertFalse(supported(image, a, d))
        image[d] = 150
        self.assertTrue(supported(image, a, d))

    def test_equal_areas_at_different_positions(self):
        from normal_parts.proposal_diffusion import BoundaryInspector

        x = np.indices((30, 30))[1]
        a, b = x < 10, x >= 20
        prior = SimpleNamespace(route="mobile", enlarged=None, predict=lambda im: a)
        model = BoundaryInspector(prior)
        model.stage = SimpleNamespace(masks=lambda im: {"extended": b, "selected": b})
        np.testing.assert_array_equal(model.predict(None), a)

    def test_replay(self):
        from pathlib import Path

        from normal_parts.proposal_diffusion_results import run

        root = Path(__file__).resolve().parents[1]
        results = run(root, root / "normal_parts_proposal_diffusion_live.json.xz")
        self.assertEqual(set(results), {"42", "7"})
        for modes in results.values():
            before = modes["before"]
            after = modes["selected"]
            for group in ("logical_anomalies", "structural_anomalies", "combined"):
                self.assertGreaterEqual(after[group]["dice"], before[group]["dice"])
            self.assertGreater(
                after["structural_anomalies"]["mean"],
                before["structural_anomalies"]["mean"],
            )
            self.assertEqual(after["structural_anomalies"]["misses"], 27)
