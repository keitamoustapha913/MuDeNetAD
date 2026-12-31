import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import mark_context as mc
from normal_parts.mark_context_stability import coverage, evaluate
from normal_parts.mark_prediction import RepeatedError


class SurfaceContextTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((80, 120, 3), 200, "B")
        self.image[36:45, 56:65] = 50
        self.hit = ((60, 40, 0), np.zeros((33, 21, 3), "B"))
        self.area = np.ones(self.image.shape[:2], bool)

    def test_pairing_preserves_centers_and_shuffles_surroundings(self):
        batch = torch.arange(3 * 11 * 6).view(3, 11, 6)
        original, shuffled = mc.pairs(batch).reshape(6, 11, 6).chunk(2)
        torch.testing.assert_close(original, batch)
        torch.testing.assert_close(shuffled[:, :7], batch[:, :7])
        torch.testing.assert_close(shuffled[:, 7:], batch[:, 7:].roll(1, 0))

    def test_vote_requires_a_majority_at_the_same_point(self):
        members = []
        for votes in ([True, False], [True, False], [False, True], [False, True]):
            member = Mock()
            member.accept.return_value = np.array(votes)
            members.append(member)
        split = mc.ContextVote((*members, None))
        self.assertFalse(split.accept(None).any())
        majority = mc.ContextVote((*members, members[0]))
        np.testing.assert_array_equal(majority.accept(None), [True, False])

    def test_invalid_fits_do_not_reduce_the_majority(self):
        with patch.object(
            mc.SurfaceContext, "fit", side_effect=[Mock(), None, None, Mock(), None]
        ) as fit:
            self.assertIsNone(mc.ContextVote.fit([1, 2], [3], 12))
        self.assertEqual([c.args[2] for c in fit.call_args_list], list(range(12, 17)))

    def test_stability_counts_healthy_alarms_and_stray_candidates_separately(self):
        scores = np.array([[2, 2, 0], [1, 2, 0], [0, 0, 2], [0, 2, 0], [0, 2, 2]])
        stats = evaluate(
            scores, np.array(["good", "x", "x"]), np.array([False, True, False]), "x"
        )
        self.assertEqual(
            stats["1"], {"groups": 5, "healthy_alarm": 1, "hit": 4, "extra": 2}
        )
        self.assertEqual(
            stats["5"], {"groups": 1, "healthy_alarm": 0, "hit": 1, "extra": 0}
        )

    def test_contrast_and_empty_proposals(self):
        profile = mc.rings(self.image, [self.hit])
        np.testing.assert_array_equal(profile[0, 0, :3], 50)
        self.assertAlmostEqual(float(mc.contrast(profile)[0]), 150 * 3**0.5, places=4)
        self.assertEqual(mc.rings(self.image, []).shape, (0, 11, 6))
        profile[:, 7:9, 3:] = 99
        self.assertLess(float(mc.contrast(profile)[0]), 3)

    def test_outline_keeps_only_connected_pixels_and_respects_material(self):
        self.image[40, 69] = 50
        model = mc.SurfaceContext(None, None, None, 2)
        self.area[:, 64:] = False
        with patch.object(model, "scores", return_value=np.array([3])):
            self.assertFalse(model.mask(self.image, [self.hit], self.area).any())
            result = model.mask(self.image, [self.hit], self.area, allow_partial=True)
        self.assertEqual(result.sum(), 72)
        self.assertFalse(result[~self.area].any())
        self.assertFalse(mc.outline(self.image, self.hit, np.full(3, 200))[40, 69])
        with patch.object(model, "scores", return_value=np.array([2])):
            self.assertFalse(
                model.mask(self.image, [self.hit], np.ones_like(self.area)).any()
            )

    def test_support_uses_disk_including_the_circumference(self):
        self.area[30, 50] = False
        self.assertTrue(mc.supported(self.area, self.hit))
        self.area[40, 50] = False
        self.assertFalse(mc.supported(self.area, self.hit))
        self.assertFalse(mc.supported(self.area, ((9, 40, 0), self.hit[1])))

    def test_coverage_counts_both_correct_and_misplaced_on_one_photo(self):
        stats = coverage(
            np.array([[2, 2, 2, 2]]),
            np.array(["good", "a", "a", "a"]),
            np.array([False, True, True, False]),
            np.array([True, True, False, False]),
        )
        self.assertEqual(
            stats["all"], {"centers": 2, "reachable": 1, "correct": 1, "misplaced": 1}
        )
        self.assertEqual(
            stats["supported"],
            {"centers": 1, "reachable": 1, "correct": 1, "misplaced": 0},
        )

    def test_context_only_reviews_empty_masks_after_weak_peak(self):
        context = Mock()
        context.mask.return_value = self.area
        model = RepeatedError((self.area, 2, 0), Mock(), 10, 4, context=context)
        with patch.object(model, "scan", return_value=([self.hit], [7])):
            self.assertIs(model.fill(self.image, self.area), self.area)
            context.mask.assert_not_called()
            self.assertTrue(model.predict(self.image).all())
            context.mask.assert_called_once()

    def test_healthy_training_is_seeded_and_validation_only_sets_limit(self):
        rng = np.random.default_rng(42)
        samples = rng.uniform(0, 200, (100, 11, 6)).astype("f")
        state = torch.get_rng_state()
        first = mc.SurfaceContext.fit(samples[:60], samples[60:], 7, steps=4)
        second = mc.SurfaceContext.fit(
            samples[:60], samples[60:][::-1].copy(), 7, steps=4
        )
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNotNone(first)
        self.assertEqual(first.limit, 2 * first.scores(samples[60:]).max())
        np.testing.assert_array_equal(first.logits(samples), second.logits(samples))
        self.assertIsNone(mc.SurfaceContext.fit(samples[:1], samples, 7))
