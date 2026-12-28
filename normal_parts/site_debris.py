"""Find texture unexplained by the learned inventory in a moving scene."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import site_enclosure as be


def detail(im):
    """Compare local contrast at several scales without absolute brightness."""
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")

    def small(a):
        return cv.resize(
            a, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv.INTER_AREA
        )

    grad = g - cv.GaussianBlur(g, (9, 9), 2)
    x = small(g)
    dx = cv.Sobel(g, cv.CV_32F, 1, 0)
    dy = cv.Sobel(g, cv.CV_32F, 0, 1)
    aa = cv.blur(small(dx * dx), (3, 3))
    bb = cv.blur(small(dy * dy), (3, 3))
    ab = cv.blur(small(dx * dy), (3, 3))
    # The smaller structure tensor eigenvalue discounts single straight edges.
    lo = np.sqrt(np.maximum(0, (aa + bb - np.hypot(aa - bb, 2 * ab)) / 2))
    return np.log1p(
        np.dstack(
            [
                small(abs(grad)),
                small(abs(g - cv.blur(g, (3, 3)))),
                lo / 4,
                np.sqrt(np.maximum(0, small(g * g) - x * x)),
                abs(x - cv.blur(x, (5, 5))),
            ]
        )
    )


def detailfit(ims, regions, seed):
    """Use normal inventory masks as targets, perturbing log contrast per photo."""
    nn = torch.nn
    x = torch.from_numpy(np.stack([detail(im) for im in ims])).permute(0, 3, 1, 2)
    y = torch.from_numpy(
        np.stack(
            [
                cv.resize(
                    m.astype("f"), x.shape[-2:][::-1], interpolation=cv.INTER_AREA
                )
                for m, r in regions
            ]
        )
    )
    a = torch.from_numpy(
        np.stack(
            [
                cv.resize(
                    r.astype("f"), x.shape[-2:][::-1], interpolation=cv.INTER_AREA
                )
                for m, r in regions
            ]
        )
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(5, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(300):
            ids = torch.randint(len(x), (4,))
            pred = net(x[ids] - 1.5 + torch.randn(4, 1, 1, 1) * 0.25)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, y[ids], weight=a[ids], pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def detailprob(net, im):
    x = torch.from_numpy(detail(im)).permute(2, 0, 1)[None]
    return cv.resize(net(x - 1.5)[0, 0].sigmoid().numpy(), im.shape[:2][::-1])


def support(area, im):
    frame = be.frame(im)
    if frame is None:
        return None
    region = be.enclosure(im.shape[:2], frame, area.margins)
    if region is None:
        return None
    pop = area.inv.pop
    peaks = be.scan(be.gradient(im), pop.radius, pop.count)
    record = be.extent_dense.observe(im, area.span.dense)
    return be.occupied(im.shape[:2], pop, peaks, record, area.span), region


def candidate(prob, pair, r):
    taken, region = pair
    edge = cv.distanceTransform(region.astype("B"), cv.DIST_L2, 3)
    away = cv.distanceTransform(np.uint8(~taken), cv.DIST_L2, 3)
    valid = (edge > 2 * r) & (away > 0.6 * r)
    n, labels = cv.connectedComponents(np.uint8((prob > 0.45) & valid))
    mass = prob * np.clip((away - 0.6 * r) / (2 * r), 0, 1)
    scores = np.bincount(labels.ravel(), weights=mass.ravel(), minlength=n)
    scores[0] = 0
    peak = scores.argmax()
    return scores[peak], (labels == peak) & valid & (prob > 0.45)


@dataclass
class Debris:
    names = ("debris_raw", "debris_adjusted", "debris_either")
    area: object
    net: object
    expected: float
    limit: np.ndarray

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(train) or not len(val):
            return None
        pairs = [support(area, im) for im in train[::4]]
        validation = [support(area, im) for im in val]
        if any(p is None for p in pairs + validation):
            return None
        return cls.fit(area, train[::4], pairs, val, validation, seed)

    @classmethod
    def fit(cls, area, images, pairs, val, validation, seed):
        net = detailfit(images, pairs, seed)
        expected = np.median([m.sum() for m, _ in pairs])
        self = cls(area, net, expected, None)
        self.limit = np.max(
            [self.inspect(im, p)[0] for im, p in zip(val, validation, strict=True)],
            axis=0,
        )
        return self

    def inspect(self, im, pair):
        score, mask = candidate(
            detailprob(self.net, im), pair, self.area.inv.pop.radius
        )
        deficit = max(0, self.expected - pair[0].sum())
        return np.array([score, score - 1.5 * deficit]), mask

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        pair = support(self.area, im)
        if pair is None:
            return [prior] * len(self.names)
        scores, mask = self.inspect(im, pair)
        return self.decide(scores, mask, prior)

    def decide(self, scores, mask, prior):
        raw, adjusted = scores > self.limit
        return [
            mask if active else prior for active in (raw, adjusted, raw or adjusted)
        ]
