"""Reconstruct missing ends from width profiles of repeated healthy components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_ends as previous
from .shared_fragments import Fragments, components


def profiles(image, parts):
    radius = int(1.25 * np.sqrt(parts.typical))
    side = 2 * radius + 1
    _, labels, stats, centers = components(image, parts.threshold)
    rows = []
    for j in np.argsort(stats[:, 4])[-parts.count :]:
        x, y, w, h, area = stats[j]
        if not 0.8 * parts.typical <= area <= 1.32 * parts.typical:
            continue
        obj = (labels[y : y + h, x : x + w] == j + 1).astype("f")
        points = np.argwhere(obj)[:, ::-1].astype("f")
        axis = cv.PCACompute(points, mean=None)[1][0]
        center = centers[j] - [x, y]
        mat = cv.getRotationMatrix2D(
            tuple(center), float(np.degrees(np.arctan2(axis[1], axis[0]))), 1
        )
        mat[:, 2] += radius - center
        width = cv.warpAffine(obj, mat, (side, side)).sum(0)
        mat[:, 2] -= mat[:, :2] @ [x, y]
        rows.append((width, mat))
    return sorted(
        rows, key=lambda row: min(row[0][:radius].max(), row[0][:radius:-1].max())
    )


@torch.random.fork_rng(devices=[])
def train_network(train, seed, paired):
    torch.manual_seed(seed)
    w = torch.tensor(np.stack(train)).float()
    _, s = w.shape
    c = s // 2
    x = torch.arange(s)
    avg = w.median(0).values
    a = avg[:c].argmax().item()
    if a < 2 or avg[a] <= 0:
        return None
    r = (avg[:c] > 0.7 * avg[a]).nonzero().flatten()
    cutoff = r[-1].item() + 1
    scale = avg[a]
    if cutoff + 3 >= c:
        return None
    model = torch.nn.Sequential(
        torch.nn.Linear(s, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, c + 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(600):
        z = w[torch.randint(len(w), (128,))]
        middle = z[:, cutoff + 3 : c].median(1).values
        cut = torch.randint(a - 2, cutoff + 3, (128, 1))
        thin = torch.minimum(z, middle[:, None] + torch.randn_like(z) * 0.6)
        damaged = torch.where(x < cut, 0.0, torch.where(x < c, thin, z))
        shift = (
            (((x - c) * damaged).sum(1) / damaged.sum(1).clamp_min(1))
            .round()
            .long()
            .clamp(0, a)
        )
        idx = (x + shift[:, None]).clamp(max=s - 1)
        obs = damaged.gather(1, idx)
        target = (z * (x < cutoff)).gather(1, idx)[:, :c] / scale
        batch = torch.cat([z, obs.flip(1), obs] if paired else [z, obs])
        pred = model(batch / scale)
        positive = torch.arange(len(batch)) >= len(batch) - len(obs)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                pred[:, 0], positive.float()
            )
            + 10 * (pred[-len(obs) :, 1:] - target).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), float(scale), cutoff


def paint(profile, mat, reverse, shape):
    radius = len(profile)
    size = 2 * radius + 1
    mask = np.zeros((size, size), "f")
    mask[:, :radius] = (abs(np.arange(size)[:, None] - radius) < profile / 2) & (
        profile > 3
    )
    if reverse:
        mask = mask[:, ::-1]
    return (
        cv.warpAffine(
            mask, mat, shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        > 0.4
    )


@dataclass
class Flare:
    parts: Fragments
    net: torch.nn.Module
    scale: float
    reference: np.ndarray
    limit: float

    @classmethod
    def learn(cls, parts, images, valid, seed, paired=True):
        if parts is None or not len(valid):
            return None
        samples = [
            v for im in images for w, _ in profiles(im, parts) for v in (w, w[::-1])
        ]
        if not samples:
            return None
        trained = train_network(samples, seed, paired)
        if trained is None:
            return None
        net, scale, cutoff = trained
        median = np.median(samples, axis=0)
        ref = median[: len(median) // 2].copy()
        ref[cutoff:] = 0
        model = cls(parts, net, scale, ref, 0.0)
        model.limit = max([0.0] + [model.rank(im)[0] for im in valid])
        return model

    @torch.no_grad()
    def rank(self, image):
        rows = profiles(image, self.parts)
        if not rows:
            return -np.inf, None
        x = np.stack([w for w, _ in rows])
        pred = self.net(
            torch.tensor(np.vstack([x, x[:, ::-1]]), dtype=torch.float32) / self.scale
        ).numpy()
        idx = int(pred[:, 0].argmax())
        reverse, j = divmod(idx, len(rows))
        return float(pred[idx, 0]), (pred[idx, 1:] * self.scale, rows[j][1], reverse)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "median", "complete"), prior)
        if prior.sum() > 20:
            return result
        score, item = self.rank(image)
        if item is None or score <= self.limit:
            return result
        profile, mat, reverse = item
        for key, width in [("median", self.reference), ("complete", profile)]:
            result[key] = prior | paint(width, mat, reverse, prior.shape)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    flare: Flare | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Flare.learn(base.base.base.fragments, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.flare is None
            else self.flare.options(image, prior)["complete"]
        )
