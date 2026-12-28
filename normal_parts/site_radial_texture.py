"""Condition patch appearance on the nearest learned component and radius."""

from dataclasses import dataclass

import numpy as np
import torch

from .site_crowd import interiorvec, locate
from .site_region_transfer import full
from .site_tile_texture import Limit, component, field, tilefit, tiles


@torch.no_grad()
def anchored(model, im, points, mask):
    c = model.crowd
    p = points[:-1]
    x = interiorvec(im, p, c.radius).astype("f")
    votes = (
        model.net(torch.from_numpy((x - model.center) / model.scale))
        .sigmoid()
        .numpy()
        .ravel()
    )
    # Pixel centers of the four-by-four tiles, in detector coordinates.
    loc = np.argwhere(mask)[:, ::-1] * 4 + 1.5
    distance = np.linalg.norm(loc[:, None] - p[:, :2], axis=2) / c.radius
    context = np.column_stack((distance.min(1).clip(0, 2), votes[distance.argmin(1)]))
    return tiles(im)[mask], context.astype("f"), (votes > 0.5).sum()


@torch.no_grad()
def response(fit, mask, x, context):
    mu, mat, net = fit
    v = np.column_stack(((x - mu) @ mat, context * 4))
    return field(mask, net(torch.from_numpy(v)).numpy().ravel())


@dataclass
class RadialTexture:
    names = ("radial_wide", "radial_patch", "radial_area", "radial_peak")
    model: object
    region: np.ndarray
    mask: np.ndarray
    fit: tuple
    limit: Limit
    low: float
    high: float
    peak: float

    @classmethod
    def learn(cls, model, ref, train, val, seed):
        if model is None or ref is None:
            return None
        c = model.crowd
        mask = c.part[2::4, 2::4]
        region = max(ref.masks, key=lambda a: (a & mask).sum())
        if (region & mask).sum() <= 0.5 * (region | mask).sum():
            return None
        rng = np.random.default_rng(seed)
        sample = []
        for im, p in zip(train, locate(c.detector, train), strict=True):
            a, ctx, _ = anchored(model, im, p, mask)
            ids = rng.integers(len(a), size=512)
            sample.append(np.column_stack((a[ids], ctx[ids])))
        data = np.vstack(sample)
        fit = tilefit(data[:, :-2].copy(), seed, data[:, -2:].copy())
        fields = [
            response(fit, mask, *anchored(model, im, p, mask)[:2])
            for im, p in zip(val, locate(c.detector, val), strict=True)
        ]
        low, high, peak = np.percentile(
            np.stack([f[mask] for f in fields]), [95, 99, 100]
        )
        return cls(
            model,
            full(region, c.part.shape),
            mask,
            fit,
            Limit.learn(mask, fields),
            low,
            high,
            peak,
        )

    def options(self, im, prior):
        same = [prior] * len(self.names)
        if prior.any() and not prior[self.region].all():
            return same
        c = self.model.crowd
        points = np.column_stack(c.detector.locate(im))
        if not points[-2, 2] > c.limit >= points[-1, 2]:
            return same
        x, y = points[:-1, :2].astype(int).T
        if not c.part[y, x].all():
            return same
        a, ctx, count = anchored(self.model, im, points, self.mask)
        if count != self.model.expected:
            return same
        return self.review(prior, response(self.fit, self.mask, a, ctx))

    def review(self, prior, f):
        m = self.mask
        same = [prior] * len(self.names)
        if prior.any():
            if (f[m] > self.limit.cut).mean() > 0.5:
                return same
            rest = prior & ~self.region
            wide = rest | full(m & (f > self.low), prior.shape)
            patch = (
                rest | full(m & (f > self.high), prior.shape)
                if f.max() > self.limit.cut
                else wide
            )
            return [wide, patch, patch, patch]
        if self.limit.check(m, f) is None:
            return same
        patch = full(component(f, m, self.high), prior.shape)
        return [prior, prior, patch, patch if f.max() > self.peak else prior]
