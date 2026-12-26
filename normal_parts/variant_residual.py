"""Estimate local damage relative to groups learned from normal appearances."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .data import pose, register, translate
from .discovery import appearance_modes, histogram
from .residual import PixelNet


def components(score, z, background, valid):
    support = (score > 0.5) & valid
    n, labels = cv.connectedComponents(np.uint8(support))
    reliable = (score - background).clip(0) * np.maximum(z - 1, 0) * support
    mass = np.bincount(labels.ravel(), weights=reliable.ravel(), minlength=n)
    mass[0] = 0
    return labels, mass


@dataclass
class VariantResidual:
    template: np.ndarray
    prototypes: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    net: PixelNet
    background: np.ndarray
    limit: float

    @classmethod
    def learn(cls, train, val, seed, *, pooled=False):
        labels = appearance_modes(train, seed)
        if len(np.unique(labels)) < 2:
            return None
        if pooled:
            labels = np.zeros_like(labels)
        aligned, template, _ = register(train)
        groups = np.unique(labels)
        hist = np.stack([histogram(im) for im in train])
        prototypes = np.stack([hist[labels == k].mean(0) for k in groups])
        centers = np.stack([aligned[labels == k].mean(0, dtype="f") for k in groups])
        scales = np.stack([aligned[labels == k].std(0, dtype="f") for k in groups])
        valid = template > 0.5
        if not valid.any():
            return None
        with torch.random.fork_rng(devices=[]):
            net = PixelNet.fit(aligned, labels, centers, scales, valid, seed)
        obj = cls(
            template, prototypes, centers, scales, net, np.zeros_like(template), 0.0
        )
        calibration = [obj.fields(im) for im in val]
        scores = np.stack([x[1] for x in calibration])
        obj.background = np.maximum(
            scores.mean(0) + 3 * scores.std(0), cv.blur(scores.max(0), (15, 15))
        )
        obj.limit = max(
            components(score, z, obj.background, valid)[1].max()
            for _, score, z in calibration
        )
        return obj

    def fields(self, image):
        shift = pose(image, self.template)
        im = translate(image, shift)
        k = np.linalg.norm(self.prototypes - histogram(image), axis=1).argmin()
        score = self.net.score(im, self.centers[k], self.scales[k])
        z = cv.blur(
            (np.abs(im - self.centers[k]) / (self.scales[k] + 5)).mean(2), (7, 7)
        )
        return shift, score, z

    def masks(self, image):
        shift, score, z = self.fields(image)
        labels, mass = components(score, z, self.background, self.template > 0.5)
        selected = mass[labels] > self.limit
        out = {}
        for name, mask in (
            ("wide", selected),
            ("tight", selected & (score > 0.75) & (z > 1.5)),
        ):
            mask = cv.morphologyEx(
                np.uint8(mask), cv.MORPH_CLOSE, np.ones((7, 7), np.uint8)
            )
            out[name] = translate(mask, -np.array(shift)) > 0
        return out


def spatial_support(images, labels):
    """Where do between-group differences exceed ordinary within-group scatter?"""
    small = np.stack(
        [cv.resize(im, (64, 64), interpolation=cv.INTER_AREA) for im in images]
    ).astype("f")
    groups = [small[labels == k] for k in np.unique(labels)]
    typical = np.stack([g.mean(0) for g in groups])
    between = typical.std(0).mean(2)
    within = np.mean([g.std(0).mean(2) for g in groups], axis=0)
    return between > within


def prefer(earlier, proposed, ratio=0.5):
    return proposed > 0 and proposed >= earlier * ratio


@dataclass
class RegisteredFallback:
    prior: object
    residual: VariantResidual | None
    patches: object
    support: int

    @classmethod
    def learn(cls, train, val, seed, *, joint=None):
        from .material_exchange import ExchangeDetector
        from .patch_balance import BalancedPatches

        prior = ExchangeDetector.learn(train, val, seed, joint=joint)
        labels = appearance_modes(train, seed)
        support = (
            int(spatial_support(train, labels).sum())
            if len(np.unique(labels)) > 1
            else 0
        )
        residual = VariantResidual.learn(train, val, seed) if support else None
        return cls(prior, residual, BalancedPatches.learn(train, val, seed), support)

    def predict(self, image):
        original = self.prior.predict(image, guard=True)
        if self.residual is not None:
            proposed = self.residual.masks(image)["wide"]
            if prefer(original.sum(), proposed.sum()):
                return proposed
        return original if original.any() else self.patches.masks(image)["stable"]
