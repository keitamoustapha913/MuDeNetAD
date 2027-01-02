"""Learn occupied space from edge-supported changes in healthy photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_free_space import Review, gray
from .shared_split_pairs import Inspector as Previous


@torch.random.fork_rng(devices=[])
def fit(xs, ys, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(xs))
    y = torch.tensor(np.stack(ys))
    net = nn.Sequential(
        nn.Conv2d(4, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(200):
        ids = torch.randint(len(x), (4,))
        d = [k for k in (1, 2) if torch.rand(()) > 0.5]
        z = net(x[ids].flip([k + 1 for k in d]))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(z, y[ids].flip(d))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def energy(g):
    return cv.morphologyEx(g, cv.MORPH_GRADIENT, np.ones((3, 3), "B"))


def features(g, ref):
    # Constant intensity shifts cancel from both local contrasts.
    maps = [energy(g) / 64.0, energy(ref) / 64.0]
    for v in (g, ref):
        f = v.astype("f")
        maps.append(abs(f - cv.GaussianBlur(f, (0, 0), 2)) / 20)
    return np.stack(
        [
            cv.resize(
                v.astype("f"), None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
            )
            for v in maps
        ]
    )


def grow(mask, width):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    return cv.dilate(mask.astype("B"), kernel) > 0


def fill(mask, width):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    closed = cv.morphologyEx(mask.astype("B"), cv.MORPH_CLOSE, kernel)
    contours = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    return cv.drawContours(np.zeros_like(closed), contours, -1, 1, -1) > 0


def teacher(g, review, cut):
    bright = cv.subtract(g, review.reference) > review.cut
    return fill((energy(g) > cut) & grow(bright, 3) & review.area, review.width)


@dataclass
class Occupancy:
    review: Review
    cut: float
    net: nn.Module

    @classmethod
    def learn(cls, images, valid, seed):
        review = Review.learn(images, valid, seed)
        if review is None:
            return None
        gs = [gray(im) for im in images[:96]]
        samples = np.concatenate([energy(g)[review.area] for g in gs])
        cut = cv.threshold(samples, 0, 255, cv.THRESH_OTSU)[0]
        xs = [features(g, review.reference) for g in gs]
        ys = [
            cv.resize(
                teacher(g, review, cut).astype("f"),
                x.shape[:0:-1],
                interpolation=cv.INTER_AREA,
            )
            for g, x in zip(gs, xs, strict=True)
        ]
        return cls(review, cut, fit(xs, ys, seed))

    @torch.no_grad()
    def masks(self, g):
        r = self.review
        x = torch.tensor(features(g, r.reference))[None]
        proposal = cv.resize(self.net(x)[0, 0].numpy(), g.shape[::-1]) > 0
        edges = energy(g) > self.cut
        return {
            "previous": r.occupied(g),
            "teacher": teacher(g, r, self.cut),
            "network": proposal,
            "edges": fill(edges & r.area, r.width),
            "joint": fill(edges & grow(proposal, r.width), r.width),
        }

    def options(self, image, prior):
        old = self.review.options(image, prior)
        inside = old["frame"]
        if inside is prior:
            return dict.fromkeys(
                ("previous", "teacher", "network", "edges", "joint"), prior
            )
        masks = self.masks(gray(image))
        result = {key: inside & ~mask for key, mask in masks.items()}
        if not result["joint"].any() or not (inside & masks["joint"]).any():
            result["joint"] = old["joint"]
        return result


@dataclass
class Inspector:
    base: Previous
    review: Occupancy | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        return cls(
            Previous.learn(sources, images, valid, seed, extra=extra),
            Occupancy.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
