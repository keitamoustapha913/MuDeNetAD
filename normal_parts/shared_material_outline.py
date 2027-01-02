"""Refine whole-region mixture alarms using learned material and local variation."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .shared_blends import Blends, loose_material, select, variability
from .shared_grain import bank, features, learnsite
from .shared_surface_origin import resize


def variation(x):
    # First three grain features are neighborhood-averaged color.
    color = x[:, :, :3]
    mean = cv.blur(color, (5, 5))
    return np.sqrt(np.maximum(0, cv.blur(color * color, (5, 5)) - mean * mean).mean(2))


def components(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    return labels, stats[1:, cv.CC_STAT_AREA]


@dataclass
class Material:
    index: int
    interior: np.ndarray
    zone: np.ndarray
    support: float
    boundary: float
    smooth: float
    largest: int

    @classmethod
    def learn(cls, index, mask, probs, fields, n):
        zone = cv.dilate(mask.astype("B"), np.ones((11, 11), "B")) > 0
        support = probs[:, mask].mean(1).min()
        boundary = np.quantile(
            np.stack([cv.blur(p, (9, 9))[mask] for p in probs[n:]]), 0.01
        )
        smooth = np.quantile(fields[:n, mask], 0.005)
        largest = max(
            components((field < smooth) & mask)[1].max(initial=0) for field in fields
        )
        return cls(index, mask, zone, support, boundary, smooth, largest)

    def unusual(self, field):
        labels, areas = components((field < self.smooth) & self.interior)
        active = np.flatnonzero(areas > self.largest) + 1
        if not len(active):
            return None
        # Restore the two-cell margin consumed by the variation window.
        raw = np.isin(labels, active)
        return self.zone & (cv.dilate(raw.astype("B"), np.ones((5, 5), "B")) > 0)

    def refine(self, prior, probabilities, field):
        p = probabilities[:, :, self.index]
        results = dict.fromkeys(("uniform", "learned", "texture", "joint"), prior)
        if p[self.interior].mean() < self.support:
            return results
        local = cv.blur(p, (9, 9))
        for name, threshold in (
            ("uniform", 1 / probabilities.shape[-1]),
            ("learned", self.boundary),
        ):
            mask = self.zone & (local > threshold)
            if mask.any():
                results[name] = resize(mask, prior.shape)
        patch = self.unusual(field)
        if patch is not None:
            results["texture"] = resize(patch, prior.shape)
        results["joint"] = (
            results["texture"] if patch is not None else results["learned"]
        )
        return results


@dataclass
class Review:
    net: torch.nn.Module
    mean: torch.Tensor
    scale: torch.Tensor
    materials: list[Material]

    @classmethod
    @torch.no_grad()
    def build(cls, images, valid, masks, seed):
        data = bank([*images, *valid])
        n = len(images)
        mean = data[:n].mean((0, 1))
        scale = data[:n].std((0, 1)).clamp_min(1e-5)
        x = (data - mean) / scale
        with torch.enable_grad():
            net = learnsite(x[:n], masks, seed)
        if net is None:
            return None
        shape = masks[0].shape
        probs = (
            torch.cat([net(a).softmax(-1) for a in x.split(10)])
            .numpy()
            .reshape(len(x), *shape, -1)
        )
        fields = np.stack([variation(a.numpy().reshape(*shape, -1)) for a in data])
        materials = [
            Material.learn(j, m, probs[:, :, :, j], fields, n)
            for j, m in enumerate(masks, 1)
            if any(loose_material(*v) for v in variability(images, [m]))
        ]
        return cls(net, mean, scale, materials) if materials else None

    @classmethod
    def learn(cls, images, valid, seed):
        model = select(images, Blends.learn(images, valid, seed))
        if model is None:
            return None
        return cls.build(images, valid, model.masks, seed)

    @torch.no_grad()
    def options(self, image, prior):
        for part in self.materials:
            if np.array_equal(prior, resize(part.zone, prior.shape)):
                a = features(image)
                p = self.net((torch.from_numpy(a) - self.mean) / self.scale).softmax(-1)
                shape = part.interior.shape
                return part.refine(
                    prior,
                    p.numpy().reshape(*shape, -1),
                    variation(a.reshape(*shape, -1)),
                )
        return dict.fromkeys(("uniform", "learned", "texture", "joint"), prior)


@dataclass
class Inspector:
    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.review is None else self.review.options(image, prior)["joint"]
        )
