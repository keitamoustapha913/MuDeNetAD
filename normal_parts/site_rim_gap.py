"""Learn missing angular sections of repeated components from healthy profiles."""

from dataclasses import dataclass

import numpy as np
import torch

from .site_ring_scale import sample


def arcfeatures(v):
    return np.stack(
        [
            np.log1p(np.ptp(v[..., a:b, :], axis=-2))
            for a, b in [(6, 24), (9, 20), (12, 26), (8, 16), (15, 22)]
        ],
        -2,
    ).astype("f")


def arcfit(bank, count, seed):
    nn = torch.nn
    data = torch.tensor(arcfeatures(bank[:, :count])).flatten(0, 1) - 4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv1d(5, 24, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, dilation=3, padding=6, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(350):
            x = data[torch.randint(len(data), (24,))]
            center = torch.randint(128, (24, 1))
            width = torch.randint(4, 36, (24, 1))
            mask = (((torch.arange(128) - center + 64) % 128 - 64).abs() < width) & (
                torch.rand(24, 1) > 0.25
            )
            replacement = torch.rand(24, 1, 1) * 2.5 - 3 + torch.randn_like(x) * 0.32
            alpha = torch.rand(24, 1, 1) * 0.25
            edited = torch.where(
                mask[:, None], alpha * x + (1 - alpha) * replacement, x
            )
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(edited)[:, 0], mask.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def arcscore(model, v):
    x = torch.tensor(arcfeatures(v).reshape(-1, 5, 128)) - 4
    return model(x)[:, 0].sigmoid().numpy().reshape(*v.shape[:-2], 128)


def limits(bank):
    profile = np.median(bank[..., :32, :], axis=(0, 1, 3))
    start = profile[:5].mean()
    bright = np.flatnonzero(profile > start + 0.25 * (profile.max() - start))
    if len(bright) < 2:
        return None
    return bright[0], bright[-1] + 1


def sector(shape, point, missing, bounds, radius):
    x, y = point
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    dist = np.hypot(xx - x, yy - y) * 10 / radius
    angle = np.arctan2(yy - y, xx - x)
    bins = np.rint(angle * len(missing) / (2 * np.pi)).astype(int) % len(missing)
    return missing[bins] & (dist >= bounds[0]) & (dist < bounds[1])


@dataclass
class RimGap:
    names = ("arc_net", "arc_confirmed")
    pop: object
    net: object
    bounds: tuple
    limit: float
    contrast: float

    @classmethod
    def fit(cls, pop, bank, valid, seed):
        k = pop.count
        bounds = limits(bank[:, :k])
        if bounds is None:
            return None
        net = arcfit(bank, k, seed)
        limit = arcscore(net, valid[:, :k]).mean(-1).max()
        contrast = np.ptp(valid[:, :k, 6:25], axis=2).min()
        return cls(pop, net, bounds, limit, contrast)

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        pop = area.inv.pop
        bank, valid = [
            np.stack([sample(im, pop, False)[1] for im in images])
            for images in (train[::4], val)
        ]
        return cls.fit(pop, bank, valid, seed)

    def review(self, prior, peaks, views):
        k = self.pop.count
        # A broken rim can lose votes to an unrelated edge.
        n = k + int(peaks[k - 1, 0] < self.pop.cutoff)
        prob = arcscore(self.net, views[:n])
        strong = (prob.mean(-1) > self.limit) & (prob.max(-1) > 0.5)
        active = prob > 0.5
        flat = np.ptp(views[:n, 6:25], axis=1) < self.contrast
        confirmed = strong & ((active & flat).sum(1) >= 3)
        out = []
        for selected in (strong, confirmed):
            if not selected.any():
                out.append(prior)
                continue
            mask = np.zeros_like(prior)
            for i in np.flatnonzero(selected):
                mask |= sector(
                    prior.shape, peaks[i, 1:], active[i], self.bounds, self.pop.radius
                )
            out.append(mask)
        return out

    def options(self, im, prior, before_ring, after_ring):
        if not np.array_equal(before_ring, after_ring) or prior.sum() > prior.size / 4:
            return [prior] * len(self.names)
        return self.review(prior, *sample(im, self.pop, False))
