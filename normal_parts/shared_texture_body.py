"""Find uncolored surfaces by learning local texture from confident color seeds."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_hidden_end import box, draw, examples, exposed, fit
from .shared_thick_parts import parts


def features(im, k):
    gray = (
        cv.cvtColor(
            cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA),
            cv.COLOR_BGR2GRAY,
        ).astype("f")
        / 255
    )
    tile = np.ones((k, k), "B")
    avg = cv.blur(gray, (k, k))
    std = np.sqrt(np.maximum(0, cv.blur(gray**2, (k, k)) - avg**2))
    return np.stack([cv.erode(gray, tile), cv.dilate(gray, tile), avg, std], axis=-1)


@torch.random.fork_rng(devices=[])
def train(images, xs, cut, k, seed, linear=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = []
    for im, x in zip(images, xs, strict=True):
        labels, ids, _, _ = parts(x, cut, k)
        fg = np.isin(labels, ids)
        bg = cv.distanceTransform((x <= cut).astype("B"), cv.DIST_L2, 3) > 4 * k
        if not bg.any() or not fg.any():
            continue
        f = features(im, k)
        for mask in (bg, fg):
            idx = rng.choice(np.flatnonzero(mask), 256)
            data.append(f.reshape(-1, 4)[idx])
    if not data:
        return None
    data = torch.from_numpy(np.stack(data).reshape(-1, 4))
    y = torch.arange(len(data)) // 256 % 2
    net = (
        nn.Linear(4, 1)
        if linear
        else nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 1))
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(500):
        idx = torch.randint(len(data), (1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(data[idx]).flatten(), y[idx].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(im):
        return net(torch.from_numpy(features(im, k))).squeeze(-1).numpy() > 0

    return predict


def bodies(mask, k):
    opened = cv.morphologyEx(
        mask.astype("B"), cv.MORPH_OPEN, np.ones((k * 2 - 1, k * 2 - 1), "B")
    )
    _, labels, stats, centers = cv.connectedComponentsWithStats(opened)
    ids = np.flatnonzero(stats[1:, 4] >= k * k * 3) + 1
    return labels, ids, stats[ids], centers[ids]


def coverage(x, labels, ids, cut):
    return np.array([(x[labels == i] > cut).mean() for i in ids])


class Body:
    def __init__(self, images, xs, n, completion, seed, linear=False):
        self.base = completion
        k, cut = completion.k, completion.cut
        self.predict = train(images[:n], xs[:n], cut, k, seed, linear)
        self.counts = [0, 0]
        self.active = False
        if self.predict is None:
            return
        counts = self.counts
        fractions = []
        features = []
        targets = []
        for i, (im, x) in enumerate(zip(images, xs, strict=True)):
            labels, ids, _, centers = bodies(self.predict(im), k)
            if len(ids) != 2:
                continue
            counts[int(i >= n)] += 1
            fractions.extend(coverage(x, labels, ids, cut))
            if i >= n:
                continue
            for f, target, center, basis in examples(x, cut, k, completion.axes):
                expected = center + basis @ target[:2]
                match = np.linalg.norm(centers - expected, axis=1).argmin()
                xy = np.argwhere(labels == ids[match])[:, ::-1]
                targets.append(box((xy - center) @ basis))
                features.append(f)
        self.active = (
            len(features) >= 2
            and counts[0] >= 0.9 * n
            and counts[1] >= 0.9 * (len(xs) - n)
        )
        if self.active:
            self.minimum = 0.8 * min(fractions)
            self.complete = fit(*exposed(np.stack(features), np.stack(targets)), seed)

    def locate(self, im, x, count):
        if not self.active:
            return None, None
        k, cut = self.base.k, self.base.cut
        labels, ids, _, _ = bodies(self.predict(im), k)
        if len(ids) == 2:
            scores = coverage(x, labels, ids, cut)
            low = ids[scores < self.minimum]
            if len(low) == 1:
                return labels == low[0], None
        if count == 1 and len(ids) == 1:
            row = next(examples(x, cut, k, self.base.axes), None)
            if row is not None:
                f, _, center, basis = row
                if f[0] >= self.base.minimum:
                    return None, draw(x.shape, center, basis, self.complete(f))
        return None, None
