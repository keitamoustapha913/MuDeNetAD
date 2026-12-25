import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from localization_metrics import BIN
from normal_parts.contact_occupancy import ContactOccupancy, observations, patches
from normal_parts.shared_inventory import rank_refinement


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.layout = SimpleNamespace(
            counts=np.array([2, 3]),
            heights=np.array([40, 60]),
            path=SimpleNamespace(
                window=np.array([[0.2, -0.25], [0.5, -0.25], [0.5, 0.25], [0.2, 0.25]])
            ),
        )
        self.boxes = np.array([[30, 40, 40, 60, 0], [130, 40, 40, 60, 0]])
        self.image = np.zeros((80, 160, 3), "uint8")

    def test_patch_labels_use_local_index_and_reflected_partner(self):
        rows = list(patches(self.image, self.boxes, [1, 1], [2, 4], self.layout))
        self.assertEqual([r[1] for r in rows], [True, False, False, False, False, True])
        self.assertEqual(rows[0][0].shape, (16, 48, 3))
        np.testing.assert_allclose(rows[0][2].mean(0), [24, 20])
        np.testing.assert_allclose(rows[-1][2].mean(0), [136, 60])

    def test_reject_only_confident_contradictions(self):
        rows = list(patches(self.image, self.boxes, [1, 1], [2, 4], self.layout))
        scores = np.array([-2.0, -7, -7, -7, -7, 4])
        self.assertIsNone(ContactOccupancy.localize(rows, scores, self.image.shape[:2]))
        scores[-1] = -6
        mask = ContactOccupancy.localize(rows, scores, self.image.shape[:2])
        self.assertTrue(mask[60, 136])
        self.assertFalse(mask[:50].any())

    def test_no_inference_without_compatible_geometry(self):
        surface = SimpleNamespace(
            boxes=lambda im: self.boxes,
            palette=np.ones(512),
            width=10,
            heights=np.array([40, 60]),
        )
        self.layout.codes = Mock(return_value=np.array([2, 4]))
        self.layout.relation = Mock()
        self.layout.relation.accepts.return_value = False
        self.assertEqual(observations(self.image, surface, self.layout), [])
        self.layout.relation.accepts.assert_called_once()
        pair = SimpleNamespace(layout=None)
        self.assertIsNone(ContactOccupancy.learn(pair, [], [], 42))

    def test_fitting_requires_generalization_on_both_classes(self):
        rows = [
            (np.full((16, 48, 3), 255 * i, "uint8"), bool(i), None) for i in [0, 1] * 8
        ]
        pair = SimpleNamespace(layout=self.layout, endpoints=None)
        state = torch.get_rng_state()
        with patch("normal_parts.contact_occupancy.observations", return_value=rows):
            model = ContactOccupancy.learn(pair, [self.image], [self.image], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(model.validation["occupied"], 1)
        self.assertEqual(model.validation["empty"], 1)
        with patch(
            "normal_parts.contact_occupancy.observations", return_value=rows[::2]
        ):
            self.assertIsNone(
                ContactOccupancy.learn(pair, [self.image], [self.image], 42)
            )

    def test_ranking_preserves_quantized_cutoff(self):
        evidence = np.tile(np.linspace(0, 1, 256), (2, 1))
        mask = np.zeros_like(evidence, bool)
        mask[0] = True
        encoded = np.rint(rank_refinement(mask, evidence) * 255)
        np.testing.assert_array_equal(encoded >= BIN, mask)
        self.assertTrue((np.diff(encoded, axis=1) >= 0).all())
        self.assertEqual(encoded[1, -1], BIN - 1)
        self.assertEqual(encoded[0, 0], BIN)


class TrackTests(unittest.TestCase):
    def setUp(self):
        from normal_parts.contact_track import ContactTrack

        normal = np.zeros((91, 221), "uint8")
        normal[40:50, 110:] = 1
        self.normal = normal
        self.track = ContactTrack.learn(np.eye(2), [normal] * 16)

    def test_learned_width_and_separation(self):
        self.assertEqual(self.track.thickness, 10)
        self.assertFalse(self.track.difference(self.normal).any())
        broken = self.normal.copy()
        broken[:, :128] = 0
        mask = self.track.difference(broken)
        self.assertTrue(mask[45, 120])
        self.assertFalse(mask[:, 145:].any())

    def test_shift_recovers_two_branches_until_they_rejoin(self):
        shifted = self.normal.copy()
        shifted[:, 110:150] = 0
        shifted[30:40, 90:150] = 1
        mask = self.track.difference(shifted)
        self.assertTrue(mask[32, 100])
        self.assertTrue(mask[45, 133])
        self.assertFalse(mask[:, 150:].any())
        shifted[:, 80:111] = 1
        self.assertFalse(self.track.difference(shifted).any())

    def test_paired_inserts_keep_destination_outside_unchanged(self):
        from normal_parts.contact_check import replace

        image = np.zeros((20, 40, 3), "uint8")
        donor = np.float32([[5, 5], [10, 5], [10, 10], [5, 10]])
        image[5:11, 5:11] = 255
        edited, mask = replace(image, donor + [20, 0], donor)
        np.testing.assert_array_equal(image[~mask], edited[~mask])
        self.assertTrue((edited[mask] == 255).all())
