from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from normal_parts.linked_count import LinkedCount, resolve


class LinkedTests(TestCase):
    def test_only_disjoint_texture_replacements_yield(self):
        count = np.array([True, False, False])
        texture = np.array([False, True, False])
        other = np.array([False, False, True])
        self.assertIs(resolve(count, texture, texture.copy()), count)
        self.assertIs(resolve(count, other, texture), other)
        self.assertIs(resolve(count, texture, None), texture)
        overlap = count | texture
        self.assertIs(resolve(count, overlap, overlap), overlap)
        empty = ~(overlap | other)
        self.assertIs(resolve(count, empty, empty), empty)

    def test_keeps_independent_color_warning(self):
        prior = Mock(route="repeated")
        result = np.array([False, True])
        prior.predict.return_value = result
        trace = prior.prior
        trace.detector.joint.composition.predict.return_value = ~result
        trace.prior.outline.masks.return_value = {
            "raw": result,
            "color": result,
            "prefer": result,
        }
        self.assertIs(LinkedCount(prior).predict(None), result)
        trace.prior.outline.masks.return_value = {"raw": result, "prefer": result}
        np.testing.assert_array_equal(LinkedCount(prior).predict(None), ~result)

    def test_unrelated_route_skips_recount(self):
        prior = Mock(route="mobile")
        self.assertIs(LinkedCount(prior).predict(None), prior.predict.return_value)
        prior.prior.detector.joint.composition.predict.assert_not_called()
