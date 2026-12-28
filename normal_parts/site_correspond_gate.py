"""Use unordered inventory only when healthy sets demonstrate a consistent mix."""

from dataclasses import dataclass

import numpy as np

from .peak_set import discover, gradient, outline, scan, support
from .site_correspond import compare, embed, fit, patches
from .site_set import sites


def collect(images, pop):
    rows = []
    for im in images:
        peaks = scan(gradient(im), pop.radius, pop.count + 3)
        rows.append((peaks, patches(im, peaks[: pop.count, 1:], 2 * pop.radius)))
    return tuple(map(np.stack, zip(*rows, strict=True)))


def calibrate(net, u, v):
    bank = embed(net, u)[:: max(1, len(u) // 64)][:64]
    val = embed(net, v)
    limit = compare(bank, val).max(0)
    order = np.random.default_rng(42).permutation(val.shape[0] * val.shape[1])
    mixed = val.reshape(-1, val.shape[-1])[order].reshape(val.shape)
    return bank, limit, float(np.mean(compare(bank, mixed)[:, 1] > limit[1]))


@dataclass
class Inventory:
    pop: object
    region: np.ndarray
    net: object
    bank: np.ndarray
    limit: np.ndarray

    @classmethod
    def learn(cls, train, val, seed, *, mobile_only=True, return_sites=False):
        pop = discover(train[::12])
        k = pop.count
        if pop.separation <= 1:
            return None, ()
        b, v = collect(val, pop)
        if np.mean((b[..., 0] > pop.cutoff).sum(1) == k) < 0.95:
            return None, ()
        a, u = collect(train, pop)
        if mobile_only:
            centers, stable, _ = sites(a[:, :k, 1:], b[:, :k, 1:], pop.radius)
            if stable >= 0.95:
                return None, ("stationary", stable, centers) if return_sites else (
                    "stationary",
                    stable,
                )
        net = fit(u, seed)
        bank, limit, rate = calibrate(net, u, v)
        if rate <= 0.5:
            return None, (rate,)
        control = calibrate(fit(u, seed, True), u, v)[2]
        if rate <= control:
            return None, (rate, control)
        region = support(train[0].shape[:2], a[:, :k, 1:], 2 * pop.radius)
        return cls(pop, region, net, bank, limit), (rate, control)

    def options(self, im, previous):
        rows, crops = collect([im], self.pop)
        active = rows[0, :, 0] > self.pop.cutoff
        if active.sum() != self.pop.count:
            mask = outline(self.pop, self.region, rows[0], active)
            return [mask] * 4
        poor, matched, gap = compare(self.bank, embed(self.net, crops))[0] > self.limit
        return [previous] + [
            self.region if alarm else previous
            for alarm in (matched, gap, matched and not poor)
        ]
