"""Learn to extend a partial color warning using synthetic examples on other products."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_chroma_context import Inspector as Previous

LEVELS = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
Y, X = np.mgrid[-32:32, -32:32].astype("f")
R = np.hypot(X, Y)


def resize(image):
    return cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)


def bank(images):
    return np.stack([resize(im) for im in images])


def crop(arr, x, y):
    return arr[..., y - 32 : y + 32, x - 32 : x + 32, :]


def difference(c, ref):
    """Match the neighborhood outside the central disk before estimating the background."""
    d = np.abs(c[None, ::4, ::4].astype("f") - ref[:, ::4, ::4])
    err = (d * (R[None, ::4, ::4, None] > 14)).mean((1, 2, 3))
    typical = ref[np.argsort(err)[:3]].astype("f").mean(0)
    return np.linalg.norm((c.astype("f") - typical) / 64, axis=2)


def example(
    images, rng, valid=None, *, irregular=False, compare=difference, donor_image=None
):
    """Paste a partly visible patch and expose only a small interior hint."""
    h, w = images.shape[1:3]
    x, y = rng.integers([32, 32], [w - 31, h - 31])
    i = rng.integers(len(images))
    c = crop(images[i] if valid is None else valid, x, y).astype("f")
    ref = crop(images, x, y)
    ids = rng.choice(len(images), 12, replace=False)
    if valid is None:
        ref = ref[ids[ids != i]]
    a = rng.uniform(6, 23)
    b = rng.uniform(3, min(14, a))
    angle = rng.uniform(0, np.pi)
    u = X * np.cos(angle) + Y * np.sin(angle)
    v = Y * np.cos(angle) - X * np.sin(angle)
    offset = rng.uniform(-0.6, 0.6) * a
    field = ((u - offset) / a) ** 2 + (v / b) ** 2
    noise = cv.resize(rng.standard_normal((8, 8)).astype("f"), (64, 64))
    truth = field + 0.18 * noise < 1
    if irregular:
        truth = np.maximum(abs(u - offset) / a, abs(v) / b) + 0.22 * noise < 1
    truth[32, 32] = True
    prompt = (
        u**2 / (a * rng.uniform(0.25, 0.65)) ** 2
        + v**2 / (b * rng.uniform(0.35, 0.9)) ** 2
        < 1
    ) & truth
    bg = rng.uniform(0, 255, 3).astype("f")
    fg = rng.uniform(0, 255, 3).astype("f")
    donor = (ref[0] if donor_image is None else crop(donor_image, x, y)).astype("f")
    overlay = donor * 0.32 + bg * 0.68 + noise[:, :, None] * 12
    overlay[prompt] = 0.85 * overlay[prompt] + 0.15 * fg
    if irregular:
        overlay = np.roll(donor, (12, -9), axis=(0, 1))
    alpha = cv.GaussianBlur(truth.astype("f"), (5, 5), rng.uniform(0.4, 1.3))[
        :, :, None
    ] * rng.uniform(0.4, 1)
    edited = np.clip(c + (overlay - c) * alpha, 0, 255).astype("B")
    return compare(edited, ref), prompt, truth


def proposals(field, prompt):
    yield prompt
    median = np.median(field[prompt])
    for fraction in LEVELS:
        _, labels = cv.connectedComponents(
            ((field > fraction * median) | prompt).astype("B")
        )
        yield np.isin(labels, np.unique(labels[prompt]))


def describe(field, prompt, masks):
    median = np.median(field[prompt])
    diff = field / max(0.1, median)
    out = []
    for m in masks:
        edge = cv.dilate(m.astype("B"), np.ones((3, 3), "B")).astype(bool) & ~m
        inner = m & cv.dilate((~m).astype("B"), np.ones((3, 3), "B")).astype(bool)
        _, _, w, h = cv.boundingRect(m.astype("B"))
        out.append(
            [
                median,
                np.log(m.sum()),
                np.log(m.sum() / prompt.sum()),
                m.sum() / (w * h),
                max(w, h) / 64,
                inner.sum() / m.sum() ** 0.5,
                *[
                    v
                    for a in (m, edge, inner)
                    for v in ([diff[a].mean(), diff[a].std()] if a.any() else [0, 0])
                ],
            ]
        )
    return np.array(out, "f")


def records(field, prompt, truth):
    masks = list(proposals(field, prompt))
    return describe(field, prompt, masks), np.array(
        [2 * (p & truth).sum() / (p.sum() + truth.sum()) for p in masks], "f"
    )


def examples(images, seed, count=500):
    rng = np.random.default_rng(seed)
    return tuple(
        map(np.stack, zip(*(records(*example(images, rng)) for _ in range(count))))
    )


@dataclass
class Ranker:
    model: nn.Module
    fixed: int

    compare = staticmethod(difference)

    @staticmethod
    def candidates(field, prompt):
        masks = list(proposals(field, prompt))
        return masks, describe(field, prompt, masks)

    @classmethod
    def learn(cls, groups, seed):
        x, y = [torch.from_numpy(np.concatenate(a)) for a in zip(*groups, strict=True)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(x.shape[-1], 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
                nn.Sigmoid(),
            )
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(600):
                ids = torch.randint(len(x), (32,))
                loss = F.mse_loss(model(x[ids])[:, :, 0], y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(model.eval(), int(y.mean(0).argmax()))

    @torch.no_grad()
    def choose(self, features):
        return int(self.model(torch.from_numpy(features)).argmax())

    def options(self, image, images, warning):
        out = dict.fromkeys(("prior", "fixed", "learned"), warning)
        if not warning.any():
            return out
        x, y, w, h = cv.boundingRect(warning.astype("B"))
        x, y = (x + w // 2) // 2, (y + h // 2) // 2
        if x < 32 or y < 32 or x + 32 > images.shape[2] or y + 32 > images.shape[1]:
            return out
        prompt = crop(resize(warning.astype("B"))[..., None], x, y)[:, :, 0] > 0
        if (
            not prompt.any()
            or 2 * x + 64 > warning.shape[1]
            or 2 * y + 64 > warning.shape[0]
        ):
            return out
        field = self.compare(crop(resize(image), x, y), crop(images, x, y))
        if np.median(field[..., prompt]) <= 0:
            return out
        masks, features = self.candidates(field, prompt)
        winner = self.choose(features)
        for name, index in [("fixed", self.fixed), ("learned", winner)]:
            if index:
                mask = warning.copy()
                mask[2 * y - 64 : 2 * y + 64, 2 * x - 64 : 2 * x + 64] |= (
                    cv.resize(masks[index].astype("f"), (128, 128)) > 0.5
                )
                out[name] = mask
        return out


@dataclass
class Inspector:
    previous: Previous
    images: np.ndarray
    ranker: Ranker

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        previous = Previous.learn(sources, images, valid, seed, extra=extra)
        groups = [examples(bank(source[:96]), seed) for source in sources]
        return cls(previous, bank(images[:96]), Ranker.learn(groups, seed))

    def predict(self, image):
        prior = self.previous.base.predict(image)
        if prior.any():
            return prior
        warning = self.previous.review.options(image, prior)["shuffle"]
        return self.ranker.options(image, self.images, warning)["learned"]
