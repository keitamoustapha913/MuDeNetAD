"""Measure how much matching context changes a patch's expected likelihood."""

import torch
from torch.nn import functional as F

from .shared_pairs import Alarm, Pairs, appearance
from .shared_totals import blocks, flatten

NAMES = ("site_log", "pair_log", "lift", "region", "standard", "standard_region")


class Likelihood(Pairs):
    def evidence(self, bank):
        paired, _ = self.attention(appearance(bank))
        plain = torch.full_like(paired, 1 / len(self.features))
        adaptive = plain + (paired - plain) * self.trust[:, None, None]

        # Encoder outputs are probability vectors. Compare expected cross-entropies.
        def surprise(w):
            return -(bank * self.predict(w).clamp_min(1e-8).log()).sum(-1)

        base = surprise(plain)
        joint = surprise(adaptive)
        return torch.stack((base, joint, joint - base), 2)

    @staticmethod
    def fields_from(values, mean, spread):
        smooth = F.avg_pool2d(
            values.transpose(1, 2).reshape(len(values), 3, 32, 32),
            3,
            1,
            1,
            count_include_pad=False,
        )
        z = (values[:, :, 2] - mean) / spread

        def regional(grid):
            b = blocks(grid[..., None])
            return flatten(b.mean(2, keepdim=True).expand_as(b)).reshape(
                len(grid), 32, 32
            )

        standard = F.avg_pool2d(
            z.reshape(len(z), 1, 32, 32), 3, 1, 1, count_include_pad=False
        )[:, 0]
        return torch.stack(
            (*smooth.unbind(1), regional(values[:, :, 2]), standard, regional(z)), 1
        )

    def calibrate(self, valid):
        v = self.evidence(valid)
        # Use a separate healthy subset to estimate spatial offsets and scales.
        ref = v[::2, :, 2]
        self.mean = ref.mean(0)
        sd = ref.std(0, unbiased=False)
        self.spread = sd.clamp_min(sd.median().clamp_min(1e-5))
        self.rule = Alarm(self.fields_from(v[1::2], self.mean, self.spread))
        return self

    def fields(self, bank):
        return self.fields_from(self.evidence(bank), self.mean, self.spread)
