"""Identify undersized additions and bent rims from normal radial profiles."""

from dataclasses import dataclass

import numpy as np
import torch

from .site_rim_gap import limits
from .site_ring_scale import edgestats, holefit, holepred, sample


def fit(bank, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = torch.from_numpy(bank[:, :, :32].reshape(-1, 32, 128)).float() / 128 - 1
        net = nn.Sequential(
            nn.Conv1d(32, 32, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 24, 5, dilation=3, padding=6, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, dilation=5, padding=10, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        n = 24

        def rnd():
            return torch.rand(n, 1)

        for _ in range(450):
            a = data[torch.randint(len(data), (n,))]
            delta = (torch.arange(128) - 128 * rnd() + 64) % 128 - 64
            width = 8 + 52 * rnd()
            u = delta / width
            mask = (u.abs() < 0.5) & (rnd() > 0.25)
            x = ((u + 0.5) * (rnd() > 0.45) + 0.25).clamp(0, 1)
            z = (
                torch.arange(32)[None, :, None]
                + (x * (4 + 9 * rnd()) * torch.sign(rnd() - 0.5))[:, None]
            )
            z = z.clamp(0, 30.99)
            b = torch.lerp(a.gather(1, z.long()), a.gather(1, z.long() + 1), z.frac())
            b = torch.where((rnd() < 0.2)[:, None], a[:, :5].mean(1, keepdim=True), b)
            alpha = mask.float()[:, None]
            alpha = (alpha * 2 + alpha.roll(1, 2) + alpha.roll(-1, 2)) / 4
            obs = a + (b - a) * alpha
            pred = net(obs)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(pred, mask.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def predict(net, x):
    return (
        net(torch.from_numpy(x[:, :, :32].reshape(-1, 32, 128)).float() / 128 - 1)[:, 0]
        .sigmoid()
        .numpy()
        .reshape(len(x), x.shape[1], 128)
    )


def rising_edge(v):
    base = np.median(v[..., :5, :], axis=(-2, -1))
    hit = v[..., 6:27, :] > base[..., None, None] + 50
    return np.where(hit.any(-2), 6 + hit.argmax(-2), 27)


def circle(v):
    x = rising_edge(v)
    theta = np.arange(128) * np.pi / 64
    design = np.stack([np.ones(128), np.sin(theta), np.cos(theta)], 0)
    w = (x < 26).astype(float)

    def solve(w):
        c = w[..., None, :] * design
        return (np.linalg.pinv(c @ design.T) @ (c @ x[..., None]))[..., 0]

    q = solve(w)
    for _ in range(3):
        valid = w * (abs(q @ design - x) < 3)
        q = solve(valid)
    return q, valid


def contraction(v, score):
    # Remove the first harmonic due to imperfect centering, then measure inward motion.
    x = np.arange(128) * np.pi / 64
    design = np.stack([np.ones(128), np.sin(x), np.cos(x)], 0)
    r = np.arange(6, 28)
    w = np.maximum(
        0, v[..., 6:28, :] - np.median(v[..., :5, :], axis=(-2, -1), keepdims=True) - 25
    ).clip(0, 75)
    mass = w.sum(-2)
    mid = np.sum(w * r[:, None], -2) / mass.clip(1)
    smoothed = mid
    for _ in range(3):
        z = smoothed @ np.linalg.pinv(design) @ design
        smoothed = np.clip(smoothed, z - 3, z + 3)
    evidence = (z - mid).clip(0, 10) * (mass > 100) * score
    return np.stack([np.roll(evidence, i, -1) for i in range(-4, 5)]).mean(0).max(-1)


def sector(a):
    # Include the material between the displaced and missing sections.
    idx = np.flatnonzero(a >= 0.5)
    if len(idx) < 2:
        return a >= 0.5
    j = np.argmax(np.diff(np.r_[idx, idx[0] + 128]))
    start = idx[(j + 1) % len(idx)]
    return (np.arange(128) - start) % 128 <= (idx[j] - start) % 128


def polar(shape, center, pop):
    y, x = np.ogrid[: shape[0], : shape[1]]
    dx = x - center[0]
    dy = y - center[1]
    return np.hypot(dx, dy) * 10 / pop.radius, (
        np.arctan2(dy, dx) * 64 / np.pi % 128
    ).astype(int) % 128


def small_mask(shape, center, v, inner, pop):
    drop = np.clip((v[:34] - v[4:38]) / 35, -1, 1).mean(-1)
    radii = np.arange(34) + 2
    valid = (radii > inner + 2) & (radii <= 20)
    if not valid.any() or drop[valid].max() <= 0:
        return None
    outer = radii[valid][drop[valid].argmax()]
    radius, _ = polar(shape, center, pop)
    return (radius >= inner) & (radius <= outer)


@dataclass
class Bend:
    pop: object
    small: object
    threshold: float
    strength: float
    net: object
    shift: float
    total: float
    high: float
    bounds: tuple
    names = ("bend_small", "bend_inward", "bend_full")

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        pop = area.inv.pop
        bank, held = [
            np.stack([sample(im, pop, False)[1] for im in images])
            for images in (train[::4], val)
        ]
        return cls.fit(pop, bank, held, seed)

    @classmethod
    def fit(cls, pop, bank, held, seed):
        n = pop.count
        bounds = limits(bank[:, :n])
        if bounds is None or n < 1:
            return None
        small = holefit(bank, n, seed, shrink=True)
        limit = max(0.0, float(holepred(small, held).max()))
        strength = np.percentile(edgestats(held)[0][:, :n], 5)
        net = fit(bank[:, :n], seed)
        all_views = np.concatenate([bank[:, :n], held[:, :n]])
        probs = predict(net, all_views)
        shift = contraction(all_views, probs).max()
        total = probs[len(bank) :].sum(-1).max()
        q, support = circle(all_views)
        valid = support.sum(-1) > 64
        if not valid.any():
            return None
        return cls(
            pop,
            small,
            limit,
            strength,
            net,
            shift,
            total,
            q[..., 0][valid].max(),
            bounds,
        )

    def options(self, im, prior):
        if prior.sum() > 8 * self.pop.radius**2:
            return [prior] * len(self.names)
        return self.review(prior, *sample(im, self.pop, False))

    def review(self, prior, peaks, views):
        n = self.pop.count
        inner, outer = self.bounds
        if not prior.any():
            strength, rise = edgestats(views)
            active = (strength >= self.strength) & (
                holepred(self.small, views) > self.threshold
            )
            mask = prior.copy()
            for i in np.flatnonzero(active[n:]) + n:
                part = small_mask(
                    prior.shape, peaks[i, 1:], views[i], rise[i], self.pop
                )
                if part is not None:
                    mask |= part
            if mask.any():
                return [mask] * len(self.names)
        v = views[:n]
        score = predict(self.net, v[None])[0]
        q, support = circle(v)
        if prior.any():
            for i in np.flatnonzero(
                (q[:, 0] > self.high)
                & (support.sum(-1) > 64)
                & (score.sum(-1) > self.total)
            ):
                center = peaks[i, 1:] + q[i, [2, 1]] * self.pop.radius / 10
                r, _ = polar(prior.shape, center, self.pop)
                if np.all(r[prior] <= outer + 4):
                    return [prior, prior, (r >= inner) & (r <= outer)]
            return [prior] * len(self.names)
        mask = prior.copy()
        for i in np.flatnonzero(
            (contraction(v, score) > self.shift) & (support.sum(-1) > 64)
        ):
            center = peaks[i, 1:] + q[i, [2, 1]] * self.pop.radius / 10
            r, a = polar(prior.shape, center, self.pop)
            mask |= (r >= inner - 3) & (r <= outer) & sector(score[i])[a]
        return [prior, mask, mask]
