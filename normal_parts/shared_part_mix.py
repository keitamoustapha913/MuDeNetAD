"""Learn an inventory of visual identities from unlabeled repeated instances."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_occurrences as occ


def patches(images, coords, k):
    result = []
    for im, points in zip(images, coords, strict=True):
        sy, sx = np.array(im.shape[:2]) / [96, 128]
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        result.append(
            [
                cv.resize(
                    cv.getRectSubPix(
                        gray,
                        (round(sx * k), round(sy * k)),
                        (float((x + 0.5) * sx - 0.5), float((y + 0.5) * sy - 0.5)),
                    ),
                    (24, 24),
                    interpolation=cv.INTER_AREA,
                )
                for y, x in points
            ]
        )
    return np.stack(result)


def encode(crops):
    x = torch.tensor(crops).float() / 255
    x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(
        0.04
    )
    return sum(x.rot90(j, (-1, -2)) for j in range(4)).flatten(2) / 4


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=250):
    torch.manual_seed(seed)
    classes = x.shape[1]
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, classes), nn.Softmax(-1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for step in range(steps):
        p = net(x + torch.randn_like(x) * 0.1)
        loss = p.sum(1).var(0).sum() - 0.5 * p.flatten(0, 1).var(0).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def support(x, pts):
    a = x[:, 0].numpy().mean(0)
    im = (a * 255).astype("B")

    mag = np.maximum(
        np.abs(cv.Sobel(a, cv.CV_32F, 1, 0)), np.abs(cv.Sobel(a, cv.CV_32F, 0, 1))
    )
    _, fg = cv.threshold(im, 0, 1, cv.THRESH_OTSU)
    _, edge = cv.threshold((mag * 100).clip(0, 255).astype("B"), 0, 1, cv.THRESH_OTSU)
    n, cc = cv.connectedComponents(fg * (1 - edge))
    y, u = pts.reshape(-1, 2).round().int().numpy().T
    votes = np.bincount(cc[y, u], minlength=n)
    votes[0] = 0
    if not votes.any():
        return None
    region = (cc == votes.argmax()).astype("B")
    yy, xx = np.where(region)
    return cv.fillConvexPoly(
        np.zeros_like(im), cv.convexHull(np.stack([xx, yy], 1).astype("i")), 1
    )


def frequencies(p):
    return F.one_hot(p.argmax(-1), p.shape[-1]).sum(1)


@dataclass
class Mix:
    net: nn.Module
    expected: torch.Tensor
    confidence: float
    agreement: tuple
    silhouettes: list

    @classmethod
    @torch.no_grad()
    def summarize(cls, net, x, v, crops):
        p = net(x)
        counts = frequencies(p)
        expected = counts.mode(0).values
        train = (counts == expected).all(1)
        valid = (frequencies(net(v)) == expected).all(1)
        shapes = []
        for j in range(len(expected)):
            group = crops[(p.argmax(-1) == j).numpy()]
            if len(group):
                mean = np.median(group, 0).astype("B")
                shapes.append(cv.threshold(mean, 0, 1, cv.THRESH_OTSU)[1])
            else:
                shapes.append(None)
        return cls(
            net,
            expected,
            float(p.max(2).values.min()),
            (int(train.sum()), int(valid.sum())),
            shapes,
        )

    @classmethod
    def learn(cls, crops, valid, seed, shuffle=False):
        x = encode(crops)
        if shuffle:
            idx = torch.randperm(
                x.shape[0] * x.shape[1], generator=torch.Generator().manual_seed(seed)
            )
            x = x.flatten(0, 1)[idx].reshape_as(x)
            crops = crops.reshape(-1, 24, 24)[idx.numpy()].reshape(crops.shape)
        return cls.summarize(fit(x, seed), x, encode(valid), crops)

    def reliable(self, ntrain, nvalid):
        return (
            int((self.expected > 0).sum()) >= 2
            and self.agreement[0] == ntrain
            and self.agreement[1] >= 0.9 * nvalid
        )

    def surplus(self, shape, labels, points, k):
        mask = np.zeros(shape, "B")
        totals = labels.bincount(minlength=len(self.expected))
        sy, sx = np.array(shape) / [96, 128]
        for j, (y, x) in zip(labels.tolist(), points.tolist(), strict=True):
            if totals[j] <= self.expected[j] or self.silhouettes[j] is None:
                continue
            size = (round(k * sx), round(k * sy))
            a = round((x + 0.5) * sx - size[0] / 2)
            b = round((y + 0.5) * sy - size[1] / 2)
            if a < 0 or b < 0 or a + size[0] > shape[1] or b + size[1] > shape[0]:
                continue
            mask[b : b + size[1], a : a + size[0]] |= cv.resize(
                self.silhouettes[j], size, interpolation=cv.INTER_NEAREST
            )
        return mask.astype(bool)

    @torch.no_grad()
    def options(self, im, s, xy, k, a, pts, area):
        n = len(self.expected)
        prior = occ.outline(a, pts, n, k, s, xy, im.shape[:2])
        result = dict.fromkeys(
            ("prior", "unguarded", "identity", "support", "complete"), prior
        )
        shortage = s[n - 1] < a[:, n - 1].min()
        extra = not shortage and s[n] > a[:, n].max()
        region = (
            cv.resize(area, im.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
            if area is not None
            else prior
        )
        if shortage:
            if area is not None:
                result["support"] = result["complete"] = region
            return result
        points = xy[: n + int(extra)]
        prob = self.net(encode(patches([im], [points.numpy()], k)))[0]
        labels = prob.argmax(-1)
        counts = labels.bincount(minlength=n)
        if extra:
            mark = self.surplus(prior.shape, labels, points, k)
            if mark.any():
                result["complete"] = mark
        elif not torch.equal(counts, self.expected):
            hull = (
                cv.resize(
                    occ.search_region(pts, n, k),
                    im.shape[1::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            result["unguarded"] = hull
            if prob.max(1).values.min() >= self.confidence:
                result["identity"] = hull
                result["support"] = result["complete"] = (
                    region if area is not None else hull
                )
        return result
