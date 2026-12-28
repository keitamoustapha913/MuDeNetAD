"""Infer missing material from the four edge profiles of a learned enclosure."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_enclosure as be
from . import site_exterior as ex


def rows_for(im, outside):
    pair = ex.signal(im, outside.model)
    if pair is None:
        return None
    origin, axes, size = be.frame(im)
    if min(size) <= 4 * outside.radius + 1:
        return None
    rows = []
    for side in range(4):
        j = side % 2
        p = origin + (side // 2) * size[1 - j] * axes[1 - j]
        grid = (
            p
            + np.arange(round(size[j]))[:, None, None] * axes[j]
            + np.arange(10 * outside.radius)[None, :, None]
            * axes[1 - j]
            * (1 - 2 * (side // 2))
        )
        s = cv.remap(pair[0], grid.astype("f"), None, cv.INTER_LINEAR)
        rows.append((s > 0).cumprod(1).sum(1))
    return rows


def encode(rows, r):
    profiles = []
    for a in rows:
        t = np.linspace(0, len(a) - 1, 256)
        x = np.interp(t.clip(2 * r, len(a) - 1 - 2 * r), np.arange(len(a)), a)
        profiles.append(x / r)
    return np.stack(profiles).astype("f")


def train_net(x, seed):
    """Identify synthetic indentations and reconstruct the clean profile jointly."""
    nn = torch.nn
    data = torch.from_numpy(x)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)

        def layer(i, o, d):
            return nn.Sequential(
                nn.Conv1d(i, o, 5, dilation=d, padding=2 * d, padding_mode="replicate"),
                nn.SiLU(),
            )

        net = nn.Sequential(
            layer(1, 12, 1),
            layer(12, 16, 3),
            layer(16, 16, 7),
            layer(16, 12, 11),
            nn.Conv1d(12, 2, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(400):
            normal = data[torch.randint(len(data), (24,))]
            center = torch.rand(24, 1) * 256
            width = 4 + torch.rand(24, 1) * 48
            t = ((torch.arange(256) - center) / width).abs()
            damage = (1 - t ** (torch.rand(24, 1) * 3 + 1)).relu() * (
                0.65 + torch.rand(24, 1) ** 2 * 6
            )
            damage *= torch.rand(24, 1) > 0.25
            altered = (normal + damage).clamp(max=10)
            pred = net(altered[:, None])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, 0], (damage > 0.15).float(), pos_weight=torch.tensor(3.0)
            ) + nn.functional.smooth_l1_loss(pred[:, 1], normal)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def response(net, x):
    pred = net(torch.from_numpy(x[:, None]))
    return pred[:, 0].sigmoid().numpy(), pred[:, 1].numpy()


def evidence(x, prob, base):
    return (prob * np.maximum(0, x - base - 0.4)).sum(1)


def score_rows(net, entries, r):
    x = np.concatenate([encode(row, r) for row in entries])
    # Undo resampling so a given physical gap scores equally on short and long sides.
    sampled = evidence(x, *response(net, x)).reshape(-1, 4)
    return sampled * np.array(
        [[len(side) / x.shape[1] for side in row] for row in entries]
    )


def calibrate(net, train, val, r):
    scores = score_rows(net, train, r)
    high = score_rows(net, val, r).max()
    return np.maximum(scores.max(0), max(high, np.percentile(scores.max(1), 95)))


def project(im, rows, r, prob, base, active):
    origin, axes, size = be.frame(im)
    mask = np.zeros(im.shape[:2], "B")
    for side in np.flatnonzero(active):
        j = side % 2
        p = origin + (side // 2) * size[1 - j] * axes[1 - j]
        inward = axes[1 - j] * (1 - 2 * (side // 2))
        a = rows[side]
        t = np.linspace(0, 255, len(a))
        expected = np.interp(t, np.arange(256), base[side]) * r
        valid = np.interp(t, np.arange(256), prob[side]) > 0.5
        valid &= (a > expected) & (a < 10 * r)
        indices = np.flatnonzero(valid)
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(run) < 2:
                continue
            top = p + run[:, None] * axes[j]
            lo = top + expected[run, None] * inward
            hi = top + (a[run, None] + 1) * inward
            cv.fillPoly(mask, [np.rint(np.vstack([lo, hi[::-1]])).astype("i")], 1)
    if not mask.any():
        return mask.astype(bool)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    return labels == (1 + stats[1:, 4].argmax())


@dataclass
class Indent:
    names = ("indent_union", "indent_repair")
    outside: object
    net: object
    limit: np.ndarray

    @classmethod
    def learn(cls, outside, train, val, seed):
        if outside is None or not len(train) or not len(val):
            return None
        banks = []
        for images in (train[::4], val):
            entries = [rows_for(im, outside) for im in images]
            if any(row is None for row in entries):
                return None
            banks.append(entries)
        net = train_net(
            np.concatenate([encode(row, outside.radius) for row in banks[0]]), seed
        )
        return cls(outside, net, calibrate(net, *banks, outside.radius))

    def review(self, im, prior, rows):
        if rows is None:
            return [prior, prior]
        r = self.outside.radius
        x = encode(rows, r)
        prob, base = response(self.net, x)
        active = (
            evidence(x, prob, base)
            * np.array([len(side) / x.shape[1] for side in rows])
            > self.limit
        )
        if not active.any():
            return [prior, prior]
        mask = project(im, rows, r, prob, base, active)
        if not mask.any() or (
            prior.any() and (prior & mask).sum() < prior.sum() * 0.25
        ):
            return [prior, prior]
        return [prior | mask, mask]

    def options(self, im, prior):
        return self.review(im, prior, rows_for(im, self.outside))
