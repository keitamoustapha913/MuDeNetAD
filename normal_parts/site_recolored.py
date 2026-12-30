"""Predict whole-component overlap when only an unusual color was reported."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_axis_fragment import direction
from .site_break import extension
from .site_stable_mass import bins


def expand(mask):
    return cv.dilate(
        mask.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    )


def views(fragment, tail):
    body = fragment.template
    center = np.argwhere(body).mean(0)[::-1]
    offsets = np.argwhere(body | tail)[:, ::-1] - center
    radius = int(np.ceil(np.linalg.norm(offsets, axis=1).max() * fragment.scale)) + 4
    size = (2 * radius + 1,) * 2
    for angle in range(0, 360, 3):
        mat = cv.getRotationMatrix2D(tuple(center), angle, fragment.scale)
        mat[:, 2] += radius - center
        grip = cv.warpAffine(body.astype("f"), mat, size)
        end = cv.warpAffine(tail.astype("f"), mat, size)
        yield cv.dilate(grip, np.ones((7, 7), "B")), end, expand(grip + end > 0.5)


def fields(image, mask, bank, margin, target=None):
    """Match the warning and bright extension independently at each pose."""
    y, x = np.rint(np.argwhere(mask).mean(0)).astype(int)
    half = len(bank[0][0]) // 2 + margin

    def crop(a):
        return cv.getRectSubPix(a.astype("f"), (2 * half + 1,) * 2, (int(x), int(y)))

    region = crop(mask)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    line = crop((gray - cv.blur(gray, (11, 11))).clip(0, 65) / 65)
    if target is not None:
        truth = crop(target)
    rows = []
    for body, tip, outline in bank:
        shape = cv.matchTemplate(region, body, cv.TM_CCORR_NORMED)
        strength = cv.matchTemplate(line, tip, cv.TM_CCORR) / max(tip.sum(), 1)
        values = [shape, strength]
        if target is not None:
            overlap = cv.matchTemplate(truth, outline.astype("f"), cv.TM_CCORR)
            values.append(2 * overlap / (outline.sum() + truth.sum()))
        rows.append(np.stack(values, 2))
    return np.stack(rows), (x - half, y - half)


def examples(train, mass, fragment, tail, bank, margin, seed):
    rng = np.random.default_rng(seed)
    origin = np.argwhere(fragment.template).mean(0)[::-1]
    offset = np.argwhere(tail)[:, ::-1] - origin
    radius = max(1, round(float(offset[:, 0].min() * fragment.scale)))
    for image in train[::8]:
        active = mass.weights[bins(image)] >= mass.threshold
        n, labels, stats, centers = cv.connectedComponentsWithStats(active.astype("B"))
        if n <= len(mass.typical):
            continue
        ids = np.argsort(-stats[1:, 4])[: len(mass.typical)] + 1
        j = rng.choice(ids)
        mask = labels == j
        if mask.sum() < 0.85 * fragment.template.sum() * fragment.scale**2:
            continue
        unit, power = direction(
            cv.absdiff(image, fragment.background), centers[j], radius
        )
        if power < 20:
            continue
        u = unit * fragment.scale
        v = u[::-1] * [1, -1]
        mat = np.stack([u, v, centers[j] - origin[0] * u - origin[1] * v], 1)
        tip = cv.warpAffine(tail.astype("f"), mat, mask.shape[::-1]) > 0.5
        target = expand(mask | tip)
        proxy = cv.dilate(mask.astype("B"), np.ones((7, 7), "B"))
        data, _ = fields(image, proxy, bank[::4], margin, target)
        rows = data.reshape(-1, 3)
        yield rows[
            np.r_[rng.integers(len(rows), size=256), np.argsort(rows[:, 2])[-128:]]
        ]


def fit(rows, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        data = torch.tensor(rows, dtype=torch.float32)
        for _ in range(600):
            batch = data[torch.randint(len(data), (256,))]
            loss = (net(batch[:, :2]).flatten() - batch[:, 2]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net.eval()


@dataclass
class Recolored:
    bank: list
    margin: int
    net: nn.Module

    @classmethod
    def learn(cls, mass, fragment, train, seed):
        tail = extension(fragment.template, fragment.appearance)
        if tail is None or not len(mass.typical):
            return None
        bank = list(views(fragment, tail))
        margin = round(15 * fragment.scale)
        rows = list(examples(train, mass, fragment, tail, bank, margin, seed))
        if not rows:
            return None
        return cls(bank, margin, fit(np.concatenate(rows), seed))

    @torch.no_grad()
    def predict(self, unseen, image, prior):
        if not prior.any() or not np.array_equal(
            prior, unseen.predict(image, np.zeros_like(prior))
        ):
            return prior
        return self.outline(image, prior)

    @torch.no_grad()
    def outline(self, image, prior):
        """Rank poses for a nonempty mask already identified as a color change."""
        features, (x, y) = fields(image, prior, self.bank, self.margin)
        scores = self.net(torch.from_numpy(features)).squeeze(-1).numpy()
        if scores.max() < 0.75:
            return prior
        i, dy, dx = np.unravel_index(scores.argmax(), scores.shape)
        shift = np.float32([[1, 0, x + dx], [0, 1, y + dy]])
        return cv.warpAffine(self.bank[i][2], shift, prior.shape[::-1]).astype(bool)
