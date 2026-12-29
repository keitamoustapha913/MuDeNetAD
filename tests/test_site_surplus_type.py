import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.peak_set import Population, outline
from normal_parts.site_surplus_type import SurplusType, partition, stamp, templates


class SurplusTests(unittest.TestCase):
    def setUp(self):
        self.pop = Population(2, 2, 0, 0)
        self.model = SimpleNamespace(
            population=self.pop,
            encoders=[(None, None, None)],
            boundary=np.zeros((32, 32), bool),
        )
        self.rows = np.array([[2, 6, 6], [1, 16, 16], [1, 26, 26]], float)
        self.prior = outline(self.pop, self.model.boundary, self.rows, np.ones(3, bool))
        self.refine = SurplusType(
            np.zeros(1), np.ones(1), np.array([1, 1]), [np.ones((3, 3), bool)] * 2, 8
        )

    def test_select_only_surplus_identity(self):
        with (
            patch(
                "normal_parts.site_surplus_type.candidates",
                return_value=(self.rows[None], None),
            ),
            patch(
                "normal_parts.site_surplus_type.embed",
                return_value=np.array([[[-1], [1], [-1]]]),
            ),
        ):
            mask = self.refine.predict(self.model, None, self.prior)
            self.assertEqual(mask.sum(), 18)
            self.assertTrue(mask[6, 6] and mask[26, 26])
            self.assertFalse(mask[16, 16])

    def test_decline_mixed_deficit_close_centers_and_other_mask(self):
        with (
            patch(
                "normal_parts.site_surplus_type.candidates",
                return_value=(self.rows[None], None),
            ),
            patch(
                "normal_parts.site_surplus_type.embed", return_value=np.ones((1, 3, 1))
            ) as embed,
        ):
            self.assertIs(self.refine.predict(self.model, None, self.prior), self.prior)
            other = ~self.prior
            self.assertIs(self.refine.predict(self.model, None, other), other)
            self.refine.separation = 20
            self.assertIs(self.refine.predict(self.model, None, self.prior), self.prior)
            self.assertEqual(embed.call_count, 1)

    def test_clip_template_at_image_edge(self):
        result = np.zeros((8, 8), bool)
        stamp(result, np.ones((5, 5), bool), 0, 0)
        self.assertEqual(result.sum(), 9)
        self.assertFalse(result[-1, -1])

    def test_split_is_independent_of_order_and_embedding_sign(self):
        bank = np.array([[[1.0, -1], [-1.0, 1]], [[-1.0, 1], [1.0, -1]]])
        for a in (bank, -bank, bank[:, ::-1]):
            center, axis = partition(a)
            np.testing.assert_array_equal(((a - center) @ axis > 0).sum(1), [1, 1])

    def test_learn_distinct_shapes_and_decline_flat_crops(self):
        im = np.zeros((32, 32, 3), "B")
        im[4:9, 4:9] = 160
        im[16:19, 16:19] = 200
        args = (np.array([[[6, 6], [17, 17]]]), np.array([[True, False]]), 9)
        result = templates([im], *args)
        self.assertEqual([x.sum() for x in result], [9, 25])
        self.assertIsNone(templates([np.zeros_like(im)], *args))
