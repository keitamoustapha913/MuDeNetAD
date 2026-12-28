"""Recheck compact part identity and contents under small changes of center."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_rim_gap import sector
from .site_ring_scale import radialmap, sample
from .site_surplus import describe, distances


def brightness(rows):
    return np.percentile(rows[..., :10, :], 90, axis=(-2, -1))


def refine(im, peaks, model):
    # Remap each neighborhood separately to keep the sampling grid small.
    radius = model.pop.radius
    half = radius // 2
    shifts = np.arange(-half, half + 1)
    offsets = np.stack(np.meshgrid(shifts, shifts), -1).reshape(-1, 2)
    views = []
    for point in peaks:
        coords = point[1:] + offsets
        probes = np.column_stack([np.zeros(len(coords)), coords])
        candidates = np.concatenate(
            [
                radialmap(im, probes[j : j + 128], 2 * radius)
                for j in range(0, len(probes), 128)
            ]
        )
        best = distances(model.bank, candidates).argmin()
        views.append(candidates[best])
    return np.stack(views)


def disk(shape, xy, r):
    return cv.circle(np.zeros(shape, "B"), tuple(np.rint(xy).astype(int)), r, 1, -1) > 0


@torch.no_grad()
def familiar(rows, model):
    if np.any(distances(model.bank, rows) > model.limit):
        return False
    labels = model.net(torch.from_numpy(describe(rows))).flatten() > 0
    return int(labels.sum()) == model.expected


def fit(bank, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Conv1d(32, 24, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, dilation=2, padding=4, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 12, 5, dilation=4, padding=8, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(12, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        b = torch.tensor(bank) / 128 - 1
        n = 24
        for _ in range(350):
            a = b[torch.randint(len(b), (n,))]
            center = torch.randint(128, (n, 1))
            width = torch.randint(3, 18, (n, 1))
            d = ((torch.arange(128) - center + 64) % 128 - 64).abs()
            mask = (d < width) & (torch.rand(n, 1) > 0.35)
            rep = a[:, :6].mean(1, keepdim=True) + torch.randn(n, 1, 1) * 0.12
            end = torch.randint(20, 33, (n, 1, 1))
            alpha = (
                mask[:, None]
                * (torch.arange(32)[None, :, None] < end)
                * (0.75 + 0.25 * torch.rand(n, 1, 1))
            )
            alpha = (alpha * 2 + alpha.roll(1, 2) + alpha.roll(-1, 2)) / 4
            x = a + (rep - a) * alpha
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x)[:, 0], mask.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def predict(net, x):
    with torch.no_grad():
        return net(torch.tensor(x) / 128 - 1)[:, 0].sigmoid().numpy()


@dataclass
class Recenter:
    model: object
    limit: float
    area: int
    radius: int
    net: object
    peak: float
    total: float
    names = ("recenter_raw", "recenter_confirmed", "recenter_total", "recenter_peak")

    @classmethod
    def learn(cls, model, train, val, seed):
        if model is None or not len(train) or not len(val):
            return None
        pop = model.pop
        bank, held = [
            np.concatenate(
                [sample(im, pop, False)[1][: pop.count, :32] for im in images]
            )
            for images in (train[::4], val)
        ]
        limit = brightness(held).max()
        net = fit(bank, seed)
        normal = predict(net, np.concatenate([bank, held]))
        r = 2 * pop.radius
        area = int(disk((2 * r + 1, 2 * r + 1), (r, r), r).sum())
        radius = round(min(x[0] for x in model.bounds) * pop.radius / 10)
        return cls(model, limit, area, radius, net, normal.max(), normal.sum(1).max())

    def contents(self, im, prior, peaks, rows):
        size = prior.sum()
        if size and size != self.area:
            return [prior, prior]
        pop = self.model.pop
        peaks, rows = peaks[: pop.count], rows[: pop.count]
        if len(peaks) != pop.count:
            return [prior, prior]
        lit = brightness(rows) > self.limit
        if size:
            match = np.array(
                [
                    np.array_equal(prior, disk(prior.shape, pt[1:], 2 * pop.radius))
                    for pt in peaks
                ]
            )
            if not match.any():
                return [prior, prior]
            lit &= match
        elif not lit.any():
            return [prior, prior]
        corrected = refine(im, peaks, self.model)
        stable = familiar(rows, self.model)
        out = []
        for check in (rows, corrected):
            active = lit & (brightness(check) > self.limit)
            if active.any():
                mask = np.zeros_like(prior)
                for pt in peaks[active]:
                    mask |= disk(prior.shape, pt[1:], self.radius)
                out.append(mask)
            elif size and stable and familiar(check, self.model):
                out.append(np.zeros_like(prior))
            else:
                out.append(prior)
        return out

    def options(self, im, prior):
        size = prior.sum()
        if size and size != self.area:
            return [prior] * len(self.names)
        pop = self.model.pop
        peaks, rows = sample(im, pop, False)
        out = self.contents(im, prior, peaks, rows)
        current = out[-1]
        if current is not prior or len(peaks) < pop.count:
            return out + [current, current]
        scores = predict(self.net, rows[: pop.count, :32])
        broad = scores.sum(1) > self.total
        sharp = scores.max(1) > self.peak
        bounds = (
            min(x[0] for x in self.model.bounds),
            max(x[1] for x in self.model.bounds),
        )
        for selected in (broad, sharp | (broad & bool(size))):
            mask = np.zeros_like(prior)
            for i in np.flatnonzero(selected):
                if size and not np.array_equal(
                    prior, disk(prior.shape, peaks[i, 1:], 2 * pop.radius)
                ):
                    continue
                mask |= sector(
                    prior.shape, peaks[i, 1:], scores[i] > 0.5, bounds, pop.radius
                )
            out.append(mask if mask.any() else current)
        return out
