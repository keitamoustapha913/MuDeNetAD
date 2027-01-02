"""Estimate camera-relative displacement despite hidden moving components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_placements import Placements
from .shared_variants import Variants, register


def correlate(features, template):
    spectrum = torch.fft.rfft2(features) * torch.fft.rfft2(template).conj()
    return torch.fft.irfft2(spectrum.sum(1), s=features.shape[-2:])


def offset(scores):
    h, w = scores.shape[-2:]
    flat = scores.flatten(1).argmax(1)
    y = (flat // w + h // 2) % h - h // 2
    x = (flat % w + w // 2) % w - w // 2
    return torch.stack([y, x], 1).numpy()


class Anchor(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(3, 8, 1), nn.SiLU(), nn.Conv2d(8, 3, 1))
        self.template = nn.Parameter(torch.randn(1, 3, *shape) * 0.01)

    def forward(self, x):
        return correlate(self.encode(x), self.template)


def hide(x, boxes):
    edited = x.clone()
    for a, b, w, h in boxes:
        mask = torch.rand(len(x)) < 0.5
        edited[mask, :, b : b + h, a : a + w] = (
            torch.rand(int(mask.sum()), 3, 1, 1) * 0.5
        )
    return edited


@torch.random.fork_rng(devices=[])
def train(x, boxes, seed, steps=160):
    torch.manual_seed(seed)
    net = Anchor(x.shape[-2:])
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(steps):
        batch = hide(x[torch.randint(len(x), (8,))], boxes)
        logits = net(batch).flatten(1)
        loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def batch(images):
    return (
        torch.from_numpy(
            np.stack([register(im)[0] for im in images]).transpose(0, 3, 1, 2).copy()
        )
        / 255
    )


@torch.no_grad()
def positions(net, reference, x):
    return np.stack([offset(correlate(x, reference)), offset(net(x))], 1)


def shift(mask, delta):
    y, x = map(int, delta)
    result = (
        cv.warpAffine(
            mask.astype("B"),
            np.float32([[1, 0, x], [0, 1, y]]),
            mask.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        > 0
    )
    return result if result.sum() == mask.sum() else mask


@dataclass
class Review:
    placements: Placements
    net: Anchor
    reference: torch.Tensor
    limits: np.ndarray

    @classmethod
    def learn(cls, images, valid, seed):
        placements = Placements.learn(
            Variants.learn(images, valid, seed), images, valid, seed
        )
        if placements is None:
            return None
        x = batch(images)
        ref = x.mean(0, keepdim=True)
        net = train(x, placements.boxes, seed)
        shifts = positions(net, ref, torch.cat([x, batch(valid)]))
        return cls(placements, net, ref, np.abs(shifts).max((0, 2)))

    def options(self, image, prior):
        outputs = dict.fromkeys(("mean", "network", "agree"), prior)
        if not prior.any():
            return outputs
        placed = self.placements.options(image, np.zeros_like(prior))["placed"]
        if not np.array_equal(prior, placed):
            return outputs
        x = batch([image])
        offsets = positions(self.net, self.reference, x)[0]
        active = np.abs(offsets).max(1) > self.limits
        scale = np.array(image.shape[:2]) / x.shape[-2:]
        for name, delta, ok in zip(("mean", "network"), offsets, active, strict=True):
            if ok:
                outputs[name] = shift(prior, np.rint(delta * scale))
        if active.all() and np.max(np.abs(offsets[0] - offsets[1])) <= 1:
            outputs["agree"] = outputs["network"]
        return outputs


@dataclass
class Inspector:
    """Apply the learned correction to a fitted inspector's live predictions."""

    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        if self.review is None:
            return prior
        return self.review.options(image, prior)["network"]
