"""Recover an inserted component from a partial color warning."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def pieces(train, region):
    rows = []
    for im in train:
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        mask = cv.morphologyEx(
            ((g > 105) & region).astype("B"), cv.MORPH_CLOSE, np.ones((7, 7), "B")
        )
        for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(c)
            a = cv.contourArea(c)
            if (
                900 < a < 8500
                and max(w, h) < 200
                and min(w, h) > 24
                and a / (w * h) > 0.25
            ):
                m = np.zeros((h, w), "B")
                cv.drawContours(m, [c], -1, 1, -1, offset=(-x, -y))
                rows.append((im[y : y + h, x : x + w], m))
    return rows


def channels(im, m):
    b, g, r = cv.split(im.astype("f"))
    return np.stack([(g - 100) / 80, (r - b) / 20, (g - b) / 20, m.astype("f")])


def make(train, parts, seed, num=1024):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(num):
        src, m = parts[rng.integers(len(parts))]
        y, x = np.where(m)
        h, w = m.shape
        mat = cv.getRotationMatrix2D(
            (x.mean(), y.mean()), rng.uniform(0, 360), rng.uniform(25, 65) / max(h, w)
        )
        mat[:, 2] += rng.uniform(26, 38, 2) - [x.mean(), y.mean()]
        z = cv.warpAffine(src, mat, (64, 64)).astype("f")
        target = cv.warpAffine(m, mat, (64, 64), flags=cv.INTER_NEAREST)
        im = train[i % len(train)]
        yy, xx = rng.integers([0, 0], np.maximum(1, np.array(im.shape[:2]) - 64))
        back = im[yy : yy + 64, xx : xx + 64].astype("f")
        lum = z.mean(-1)
        weight = (
            cv.resize(
                rng.uniform(0.15, 1, (5, 5)).astype("f"),
                (64, 64),
                interpolation=cv.INTER_CUBIC,
            )
            * lum
            / 150
        )
        tint = rng.normal(size=3)
        tint = tint / np.linalg.norm(tint) * rng.uniform(25, 100)
        z = (z * rng.uniform(0.55, 1.3) + weight[:, :, None] * tint).clip(0, 255)
        alpha = cv.GaussianBlur(target.astype("f"), (3, 3), 0.65)[:, :, None]
        obs = back + alpha * (z - back)
        noise = cv.resize(
            rng.normal(size=(5, 5)).astype("f"), (64, 64), interpolation=cv.INTER_CUBIC
        )
        seedmask = target.astype(bool) & (weight + noise * 0.45 > rng.uniform(0.2, 1.3))
        if not seedmask.any():
            continue
        rows.append(np.vstack([channels(obs, seedmask), target[None]]))
    return torch.from_numpy(np.stack(rows)) if rows else None


def fit(data, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        for i, d in enumerate([1, 1, 2, 4, 8, 4, 2, 1]):
            layers.extend(
                [
                    nn.Conv2d(4 if i == 0 else 12, 12, 3, padding=d, dilation=d),
                    nn.SiLU(),
                ]
            )
        net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for i in range(450):
            batch = data[torch.randint(len(data), (8,))]
            pred = net(batch[:, :4])
            loss = nn.functional.binary_cross_entropy_with_logits(pred, batch[:, 4:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def probability(net, im, m):
    x, y, w, h = cv.boundingRect(m.astype("B"))
    side = max(64, round(max(w, h) * 1.5))
    mat = np.array(
        [
            [64 / side, 0, 32 - (x + w / 2) * 64 / side],
            [0, 64 / side, 32 - (y + h / 2) * 64 / side],
        ]
    )
    a = cv.warpAffine(im, mat, (64, 64))
    b = cv.warpAffine(m.astype("B"), mat, (64, 64), flags=cv.INTER_NEAREST)
    batch = torch.tensor(
        np.stack([np.rot90(channels(a, b), i, (1, 2)) for i in range(4)])
    )
    q = net(batch)[:, 0].sigmoid().numpy()
    p = np.mean([np.rot90(v, -i) for i, v in enumerate(q)], 0)
    return cv.warpAffine(p, cv.invertAffineTransform(mat), m.shape[::-1])


def spread(im, m):
    a = im[m.astype(bool)].astype("f")
    return np.ptp(a.mean(0))


@dataclass
class Tinted:
    net: object
    limit: float
    light: float
    minimum: int
    names = ("tinted_color", "tinted_bright", "tinted_partial")

    @classmethod
    def learn(cls, area, train, val, seed):
        if (
            area is None
            or not len(train)
            or not len(val)
            or min(train[0].shape[:2]) < 64
        ):
            return None
        region = area.inv.region
        parts = pieces(train[::4], region)
        held = pieces(val, region)
        if not parts or not held:
            return None
        data = make(train[::4], parts, seed)
        if data is None:
            return None
        return cls.calibrate(fit(data, seed), held)

    @classmethod
    def calibrate(cls, net, held):
        limit = max(spread(im, m) for im, m in held)
        light = np.percentile([im[m > 0].mean() for im, m in held], 75)
        return cls(net, limit, light, min(int(m.sum()) for _, m in held))

    def options(self, im, m):
        if not m.any() or spread(im, m) <= 1.5 * self.limit:
            return [m] * len(self.names)
        prob = probability(self.net, im, m)
        wide = m | (prob > 0.5)
        if im[m].mean() <= self.light:
            return [wide, m, m]
        # A small warning can cover only a highlight on a larger object.
        partial = m | (prob > 0.1) if m.sum() < self.minimum else wide
        return [wide, wide, partial]
