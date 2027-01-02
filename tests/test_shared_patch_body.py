import unittest

import numpy as np

from normal_parts import shared_patch_body as body


class BodyTests(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[4, 4], [16, 4]])
        self.regions = body.balance.partition((10, 22), self.centers)
        self.left = np.zeros_like(self.regions, bool)
        self.left[3:6, 3:6] = True
        self.right = np.roll(self.left, 12, axis=1)
        self.both = self.left | self.right

    def predict(self, mask, field):
        return body.correct(
            body.bodies(mask, 5), field, 100, self.regions, self.centers, 0.5
        )

    def test_existing_part_with_color_loss_keeps_its_own_outline(self):
        np.testing.assert_array_equal(
            self.predict(self.both, self.left * 200), self.right
        )

    def test_missing_part_uses_learned_center_displacement_in_both_directions(self):
        for one, other in [(self.left, self.right), (self.right, self.left)]:
            np.testing.assert_array_equal(self.predict(one, one * 200), other)

    def test_balanced_color_keeps_both_parts(self):
        np.testing.assert_array_equal(
            self.predict(self.both, self.both * 200), self.both
        )

    def test_unmatched_body_is_separate_from_known_pair(self):
        extra = np.roll(self.left, 6, axis=1)
        np.testing.assert_array_equal(
            self.predict(self.both | extra, self.both * 200), extra
        )

    def test_training_samples_exclude_ambiguous_margins(self):
        field = np.zeros((32, 32), "B")
        field[8:24, 8:24] = 200
        ids = body.examples(field, 100, 5, np.random.default_rng(42))
        self.assertTrue((field.ravel()[ids[:128]] == 200).all())
        self.assertTrue((field.ravel()[ids[128:]] == 0).all())
        self.assertIsNone(body.examples(field, 255, 5, np.random.default_rng(42)))

    def test_reference_ignores_unpaired_examples(self):
        paired = body.bodies(self.both, 5)
        single = body.bodies(self.left, 5)
        floor = body.reference([paired, single], [self.both * 200, self.left * 0], 100)
        self.assertEqual(floor, 1)

    def test_texture_descriptors_only_use_gray_image(self):
        features = body.descriptors(np.full((32, 32), 48, "B"), 5)
        self.assertEqual(features.shape, (32, 32, 15))
        np.testing.assert_array_equal(features[0, 0, 2:5], [1, 0, 0])

    def test_terminal_moves_prediction_along_learned_direction(self):
        field = np.zeros_like(self.left, dtype="B")
        field[4, 4:15] = 200
        proposal = body.anchor(
            self.left, np.array([4, 4]), self.centers, field, self.right
        )
        np.testing.assert_array_equal(proposal, np.roll(self.left, 10, axis=1))
        vertical = body.anchor(
            self.left.T, np.array([4, 4]), self.centers[:, ::-1], field.T, self.right.T
        )
        np.testing.assert_array_equal(vertical, proposal.T)

    def test_no_distant_material_uses_original_prediction(self):
        proposal = body.anchor(
            self.left, np.array([4, 4]), self.centers, self.left.astype("B"), self.right
        )
        np.testing.assert_array_equal(proposal, self.right)

    def test_link_evidence_only_applies_to_unresolved_pairs(self):
        field = self.both.astype("B") * 200
        field[4, 4:17] = 200
        row = body.bodies(self.both, 5)
        for mask in (self.left, self.both):
            out = body.refinements(row, field, self.centers, 5, mask)
            self.assertFalse(out["tethered"][4, 10])
            self.assertEqual(out["linked"][4, 10], mask is self.both)
