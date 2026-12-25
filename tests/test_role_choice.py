import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.role_choice import RoleChoice, strongest
from normal_parts.role_choice_results import run
from normal_parts.soft_layout import OccupancyNet, RoleEvidence, examples


class RoleChoiceTest(unittest.TestCase):
    def setUp(self):
        points = np.random.default_rng(42).normal(size=(30, 3, 2)) + np.array(
            [[10, 10], [80, 10], [10, 80]]
        )
        self.sets = [examples(points), examples(points[:, :2])]
        self.data = self.sets[0][0]

    def test_strongest_keeps_one_candidate(self):
        net = OccupancyNet()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        data = RoleEvidence(
            torch.tensor([[[0.0, 0.0, 0.0, 0.6], [0.0, 0.0, 0.0, 0.4]]]),
            torch.tensor([[[0.0, 0.0], [100.0, 0.0]]]),
            None,
            None,
        )
        np.testing.assert_array_equal(strongest(net, data), [[0.0, 0.0]])
        np.testing.assert_allclose(net.predict(data), [[40.0, 0.0]], atol=1e-5)

    def test_distance_transform_preserves_input(self):
        net = RoleChoice()
        net.score = torch.nn.Identity()
        x = torch.tensor([[[0.3, 0.5, np.log(4), 0.2]]], dtype=torch.float32)
        before = x.clone()
        torch.testing.assert_close(net(x), torch.tensor([[[0.3, 0.5, 0.75, 0.2]]]))
        torch.testing.assert_close(x, before)

    def test_fit_deterministic_and_permutation_equivariant(self):
        first = RoleChoice.fit(self.sets, 7, steps=10)
        second = RoleChoice.fit(self.sets, 7, steps=10)
        x = self.data.features
        torch.testing.assert_close(first(x).flip(1), second(x.flip(1)))
        np.testing.assert_array_equal(
            first.predict(self.data), second.predict(self.data)
        )

    def test_normal_calibration(self):
        net = RoleChoice()
        center, other = net.endpoints(self.data)
        for t in [-1.0, 0.25, 2.0]:
            scale = net.calibrate(self.data, center + t * (other - center))
            self.assertAlmostEqual(scale, np.clip(t, 0, 1), places=4)
        self.data.predictions = self.data.centers.expand_as(self.data.predictions)
        self.assertEqual(net.calibrate(self.data, center), 0.0)

    def test_readout_matches_simple_control(self):
        def read(name):
            return json.loads(Path(f"normal_parts_{name}_results.json").read_text())

        old = read("soft_layout")
        for seed, products in read("role_choice").items():
            for name, row in products.items():
                reference = old[seed][name]
                for split in ("val", "good"):
                    self.assertEqual(
                        row[split]["errors"]["strongest"],
                        reference[split]["errors"]["mass"],
                    )
                if "vacancy" in row:
                    prior = reference["vacancy"]
                    self.assertEqual(
                        row["vacancy"]["limits"]["strongest"], prior["limits"]["mass"]
                    )
                    for key, (_, masks) in row["vacancy"]["images"].items():
                        self.assertEqual(
                            masks["strongest"], prior["images"][key][1]["mass"]
                        )

    def test_held_product_masks(self):
        for products in run(Path(".")).values():
            self.assertEqual(len(products), 5)
            study = products["pushpins"]
            for key in ["strongest", "bounded"]:
                self.assertLess(study["errors"][key], study["errors"]["held"])
                self.assertGreater(
                    study["masks"][key]["mean"], study["masks"]["held"]["mean"]
                )
