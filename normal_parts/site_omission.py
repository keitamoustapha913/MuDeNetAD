"""Learn which region lost a recurring part of its appearance distribution."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_neighbor import outline
from .site_region_transfer import full, probabilities


def features(im):
    a = cv.blur(
        cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f"),
        (3, 3),
    )
    return np.concatenate([a, a - np.roll(a, 1, axis=-1)], 2)


def summary(x):
    return np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], axis=-2).astype(
        "f"
    )


def omissions(train, masks, seed, count=1800):
    rng = np.random.default_rng(seed)
    z = []
    for i in range(count):
        a = features(train[i % len(train)])[masks[rng.integers(len(masks))]]
        j = rng.integers(len(a), size=1024)
        v = a[j]
        d = v @ rng.standard_normal(6)
        lost = d < np.quantile(d, rng.uniform(0.08, 0.55))
        v[lost] = v[rng.choice(np.flatnonzero(~lost), lost.sum())]
        z.append(summary(v))
    return np.stack(z)


def fit(real, fake, s):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        a = torch.from_numpy(real).flatten(1)
        b = torch.from_numpy(fake).flatten(1)
        mean = a.mean(0)
        std = a.std(0).clip(1)
        net = nn.Sequential(
            nn.Linear(a.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(500):
            x = torch.cat([v[torch.randint(len(v), (64,))] for v in (a, b)])
            pred = net((x - mean) / std).ravel()
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, (torch.arange(128) >= 64).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), mean, std


@torch.no_grad()
def score(model, x):
    net, mean, std = model
    return net((torch.from_numpy(x).flatten(-2) - mean) / std)[..., 0].numpy()


def describe(im, masks):
    a = features(im)
    return np.stack([summary(a[m]) for m in masks])


def intrusions(ref, im):
    p = probabilities(ref.model, im)
    regions = np.logical_or.reduce(ref.masks)
    return np.stack(
        [
            cv.blur(np.maximum(p[:, :, j] - ref.mean[:, :, j], 0), (7, 7))
            * (regions & ~m)
            for j, m in enumerate(ref.masks)
        ]
    )


@dataclass
class Omission:
    ref: object
    model: tuple
    bound: np.ndarray
    margin: float
    peaks: np.ndarray
    names = (
        "omission_rank",
        "omission_tail",
        "omission_unique",
        "omission_agree",
        "omission_material",
        "omission_move",
    )

    @classmethod
    def learn(cls, ref, train, val, seed):
        if (
            ref is None
            or len(ref.masks) < 2
            or not all(m.any() for m in ref.masks)
            or not len(train)
            or not len(val)
        ):
            return None
        bank = np.stack([describe(im, ref.masks) for im in train])
        held = np.stack([describe(im, ref.masks) for im in val])
        model = fit(bank.reshape(-1, 7, 6), omissions(train, ref.masks, seed), seed)
        both = np.vstack([bank, held])
        scores = score(model, both)
        margin = np.percentile(np.diff(np.sort(scores)[:, -2:], axis=1), 95)
        peaks = np.max([intrusions(ref, im).max((1, 2)) for im in val], 0)
        return cls(ref, model, both[:, :, :2].max(0), margin, peaks)

    def options(self, im, m):
        if m.any():
            return [m] * len(self.names)
        x = describe(im, self.ref.masks)
        q = score(self.model, x)
        j = q.argmax()
        selected = q[j] > 0 and q[j] - np.sort(q)[-2] > self.margin
        low = (x[:, :2] > self.bound).sum((1, 2)) >= 2
        mask = self.ref.masks[j]
        ranked = full(mask, m.shape) if selected else m
        tail = (
            full(
                np.logical_or.reduce(
                    [a for a, b in zip(self.ref.masks, low, strict=True) if b]
                ),
                m.shape,
            )
            if low.any()
            else m
        )
        unique = tail if low.sum() == 1 else m
        if not selected or not low[j] or low.sum() != 1:
            moved = m
            if selected:
                field = intrusions(self.ref, im)[j]
                if field.max() > self.peaks[j]:
                    moved = outline(field, m.shape, 0.3)
            return [ranked, tail, unique, m, m, moved]
        prob = probabilities(self.ref.model, im)[:, :, j]
        area = mask & (cv.blur(prob, (7, 7)) > 0.5)
        trimmed = full(area, m.shape) if area.any() else ranked
        return [ranked, tail, unique, ranked, trimmed, trimmed]
