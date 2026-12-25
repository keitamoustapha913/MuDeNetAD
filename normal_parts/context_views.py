"""Discover which landmark patches can predict the product outside all patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .discovery import feature_modes
from .landmark_pair import ViewNet
from .landmark_targets import correspondence


def observe(image, points, radius):
    """Use disjoint context and patch pixels, with no supplied product axes."""
    outside = np.ones(image.shape[:2], np.uint8)
    patches = []
    for x, y in np.rint(points).astype(int):
        region = np.s_[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius]
        outside[region] = 0
        patches.append(cv.resize(image[region], (24, 24), interpolation=cv.INTER_AREA))
    context = (
        cv.calcHist([image], [0, 1, 2], outside, [4] * 3, [0, 256] * 3).flatten() ** 0.5
    )
    return np.stack(patches), context


def features(patches):
    gray = np.stack(
        [cv.cvtColor(p, cv.COLOR_BGR2GRAY) for p in patches.reshape(-1, 24, 24, 3)]
    ).astype("f")
    gray = gray.reshape(*patches.shape[:2], -1)
    return gray - gray.mean(-1, keepdims=True)


def collect(images, points, centers, radius):
    def row(im, p):
        ids = linear_sum_assignment(cdist(centers, p))[1]
        return observe(im, p[ids], radius)

    return tuple(
        map(np.stack, zip(*(row(im, p) for im, p in zip(images, points, strict=True))))
    )


@dataclass
class ContextViews:
    centers: np.ndarray
    radius: int
    modes: np.ndarray
    networks: dict
    accuracy: list
    log_ratios: list | None = None

    @classmethod
    def fit(
        cls,
        train,
        points,
        validation,
        validation_points,
        radius,
        seed,
        *,
        cross_fit=False,
    ):
        centers = correspondence(points).mean(0)
        patches, context = collect(train, points, centers, radius)
        val, held = collect(validation, validation_points, centers, radius)
        return cls.learn(
            centers, radius, patches, context, val, held, seed, cross_fit=cross_fit
        )

    @classmethod
    def learn(
        cls, centers, radius, patches, context, val, held, seed, *, cross_fit=False
    ):
        labels = feature_modes(context, seed)
        modes = np.stack([context[labels == j].mean(0) for j in np.unique(labels)])
        model = cls(centers, radius, modes, {}, [])
        expected = model.classes(held)
        if cross_fit:
            model.log_ratios = []
        if len(modes) < 2 or (not cross_fit and len(np.unique(expected)) != len(modes)):
            return model
        x, v = features(patches), features(val)
        with torch.random.fork_rng(devices=[]):
            for j in range(len(centers)):
                net = ViewNet.fit(x[:, j], labels, seed)
                correct = net.classify(v[:, j]) == expected
                model.accuracy.append(float(correct.mean()))
                if cross_fit:
                    from .link_evidence import evidence, held_out

                    ratio = evidence(held_out(x[:, j], labels, seed), len(modes))
                    model.log_ratios.append(ratio)
                    accept = ratio > 0
                else:
                    accept = correct.all()
                if accept:
                    model.networks[j] = net
        return model

    def classes(self, context):
        return cdist(context, self.modes).argmin(1)

    def predict(self, patches):
        x = features(patches)
        return {j: net.classify(x[:, j]) for j, net in self.networks.items()}


def choose_views(inventory, train, validation, seed, *, cross_fit=False):
    """Use complete, partial or absent predictability to select a spatial model."""

    def points(images):
        return np.stack(
            [inventory.model.locate(im)[0][: inventory.model.count] for im in images]
        )

    model = ContextViews.fit(
        train,
        points(train),
        validation,
        points(validation),
        round(inventory.radius),
        seed,
        cross_fit=cross_fit,
    )
    links = sorted(model.networks)
    if not links:
        route = "variable_regions"
    elif len(links) == len(model.centers):
        route = "joint"
    else:
        route = "landmark_motion"
    return {
        "route": route,
        "links": links,
        "centers": model.centers.tolist(),
        "modes": len(model.modes),
        "accuracy": model.accuracy,
        **({"log_ratios": model.log_ratios} if cross_fit else {}),
    }
