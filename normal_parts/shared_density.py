"""Estimate local feature compatibility by contrasting real and rescaled neighborhoods."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def features(image):
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    b, g, r = cv.split(small.astype("f"))
    y = (r + 2 * g + b) / 4
    bands = [y, b - r, 2 * g - b - r]
    for width in (3, 7, 15):
        low = cv.blur(y, (width, width))
        bands.append(abs(y - low))
        y = low
    values = np.stack(bands, axis=-1)
    result = []
    for size in (5, 13, 27):
        avg = cv.blur(values, (size, size))
        std = np.sqrt(np.maximum(0, cv.blur(values**2, (size, size)) - avg**2))
        result.extend([avg[::2, ::2], std[::2, ::2]])
    return torch.from_numpy(np.concatenate(result, axis=-1))


class Density:
    @torch.random.fork_rng(devices=[])
    def __init__(self, train, valid, seed):
        torch.manual_seed(seed)
        parts = []
        for i, im in enumerate(train):
            f = features(im).flatten(0, 1)
            factor = (0.55, 1.8, 2.4)[i % 3]
            altered = cv.resize(
                im, None, fx=factor, fy=factor, interpolation=cv.INTER_LINEAR
            )
            if factor > 1:
                h, w = im.shape[:2]
                y, x = (
                    (i * 83) % (altered.shape[0] - h),
                    (i * 127) % (altered.shape[1] - w),
                )
                altered = altered[y : y + h, x : x + w]
            d = features(altered).flatten(0, 1)
            parts.append(
                torch.stack([a[torch.randint(len(a), (1024,))] for a in (f, d)])
            )
        x, z = torch.cat(parts, dim=1)
        self.std, self.mean = torch.std_mean(x, 0)
        x, z = self.transform(x), self.transform(z)
        n = x.shape[1]
        self.net = nn.Sequential(
            nn.Linear(n, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.004)
        for i in range(1400):
            a = x[torch.randint(len(x), (512,))]
            mixed = z[torch.randint(len(z), (512,))]
            normal, noise = self.net(torch.cat([a, mixed])).chunk(2)
            loss = (
                nn.functional.softplus(normal).mean()
                + nn.functional.softplus(-noise).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.ceiling = np.max([self.maps(im) for im in valid], 0)
        self.limit = self.ceiling.max((1, 2))
        self.ceiling = np.stack(
            [cv.dilate(f, np.ones((13, 13), "B")) for f in self.ceiling]
        )

    def transform(self, x):
        return torch.asinh((x - self.mean) / self.std.clamp_min(0.01))

    @torch.no_grad()
    def maps(self, im):
        field = self.net(self.transform(features(im))).numpy()[..., 0]
        return np.stack([cv.blur(field, (w, w)) for w in (3, 7, 13)])

    def options(self, im):
        fields = self.maps(im)
        h, w = im.shape[:2]
        for j, field in enumerate(fields):
            for mode, baseline in (
                ("global", self.limit[j]),
                ("local", self.ceiling[j]),
            ):
                excess = field - baseline
                if excess.max() <= 0:
                    continue
                for margin in (1, 3):
                    region = (
                        cv.resize(field, (w, h))
                        > field[np.unravel_index(excess.argmax(), field.shape)] - margin
                    )
                    seed = cv.resize(excess, (w, h)) > 0
                    _, labels = cv.connectedComponents(region.astype("B"))
                    ids = np.unique(labels[seed & region])
                    if len(ids):
                        yield (
                            f"{mode}{j}_{margin}",
                            (float(excess.max()), np.isin(labels, ids)),
                        )


def large_shift(summary):
    """Require a substantial region that persists under stronger smoothing."""
    _, area = summary.get("local1_3", (0, 0))
    excess, broad = summary.get("local2_3", (0, 0))
    support = (4 * 13) ** 2
    return (
        excess > 1.5
        and 3 * support <= area <= 10 * support
        and area <= broad <= 2 * area
    )


class ScaleReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_intrusion import IntrusionReview

        prior = IntrusionReview.learn(train, valid, seed)
        return cls(
            prior, Density(train, valid, seed) if prior.exposure is not None else None
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or prior.any():
            return prior
        options = dict(self.model.options(image))
        if large_shift(
            {
                k: (round(delta, 4), int(mask.sum()))
                for k, (delta, mask) in options.items()
            }
        ):
            return options["local1_3"][1]
        return prior
