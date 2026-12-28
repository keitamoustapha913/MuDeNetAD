"""Discover sites by sharing a learned amount of movable material between them."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist

from .site_set import partition
from .site_stable_mass import bins, fit


def weights(images, seed):
    """Fit the occupancy objective initially on the entire field of view."""
    small = images[:, ::2, ::2]

    def counts(image):
        return np.bincount(bins(image).ravel(), minlength=512)

    rows = np.stack([counts(im) for im in small]).astype("f")[:, None, :]
    median = np.median(small[::8], axis=0).astype("B")
    return fit(rows, counts(median).astype("f")[None], seed)


def average(images, table):
    field = np.zeros(images[:, ::2, ::2].shape[1:3], "f")
    for image in images:
        field += table[bins(image[::2, ::2])]
    return field / len(images)


def candidates(field):
    """Take connected regions at least half the area of the largest one."""
    gray = np.uint8(np.clip(field * 255 / max(field.max(), 1e-10), 0, 255))
    _, mask = cv.threshold(gray, 0, 1, cv.THRESH_OTSU)
    _, _, stats, points = cv.connectedComponentsWithStats(mask)
    area = stats[1:, cv.CC_STAT_AREA]
    order = np.argsort(-area)
    if len(order) == 0:
        return np.empty((0, 2))
    keep = order[area[order] >= area.max() / 2]
    return points[1:][keep] * 2


def contrast(images):
    median = np.median(
        np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]), axis=0
    ).astype("f")
    return abs(median - cv.blur(median, (25, 25)))


def alignment(images, centers):
    """Rank observed contrast against every cyclic shift of the learned borders."""
    labels, _ = partition(images.shape[1:3], centers)
    labels = labels.astype("f")
    kernel = np.ones((7, 7), "B")
    edges = cv.dilate(labels, kernel) != cv.erode(labels, kernel)
    detail = contrast(images)
    scores = np.fft.irfft2(
        np.fft.rfft2(detail.astype(float)) * np.fft.rfft2(edges).conj(), s=edges.shape
    )
    return float(np.mean(scores < scores[0, 0] - 1e-8))


def refine(images, table, centers, steps=250, *, borders=False):
    """Adjust soft nearest-site assignments to balance mass across healthy images."""
    scale = np.median(np.sort(cdist(centers, centers), axis=1)[:, 1])
    mass = np.stack([table[bins(im[::4, ::4])] for im in images])
    yy, xx = np.indices(mass.shape[1:3]).reshape(2, -1)
    if borders:
        texture = contrast(images[::8])[::4, ::4]
        evidence = torch.from_numpy((texture / max(texture.mean(), 1e-6)).ravel())
    xy = torch.tensor(np.stack([xx, yy], 1) * 4 / scale, dtype=torch.float32)
    # Rescale to avoid subnormal products with near-zero assignment weights.
    mass /= max(mass.max(), 1e-20)
    mass[mass < 1e-10] = 0
    values = torch.from_numpy(mass.reshape(len(images), -1))
    start = torch.tensor(centers / scale, dtype=torch.float32)
    z = start.clone().requires_grad_()
    opt = torch.optim.Adam([z], lr=0.012)
    for i in range(steps):
        d = 2 * (xy @ z.T) - z.square().sum(1)
        logits = d * (6 + 24 * i / steps)
        assignment = torch.softmax(
            (logits - logits.amax(1, keepdim=True)).clamp_min(-40), dim=1
        )
        q = values @ assignment
        loss = ((q / q.mean().clamp_min(1e-12) - 1) ** 2).mean() + 0.002 * (
            (z - start) ** 2
        ).mean()
        if borders:
            uncertain = (assignment * (1 - assignment)).sum(1)
            loss = loss - 0.01 * (uncertain @ evidence) / uncertain.sum().clamp_min(
                1e-6
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return visible_centers(images.shape[1:3], z.detach().numpy() * scale, centers)


def visible_centers(shape, fitted, initial):
    """Recover physical centers when optimized bisectors have off-image generators."""
    bounds = np.array(shape[::-1]) - 1
    if np.all((fitted >= 0) & (fitted <= bounds)):
        return fitted
    # Symmetric movement of adjacent generators can preserve their shared edge.
    # Recenter the partition together to avoid moving just one side of such a pair.
    labels, _ = partition(shape, fitted)
    index = labels.ravel() - 1
    area = np.bincount(index, minlength=len(fitted))
    if not area.all():
        return initial.copy()
    return np.stack(
        [
            np.bincount(index, weights=ax.ravel()) / area
            for ax in np.indices(shape)[::-1]
        ],
        axis=1,
    )


@dataclass
class Geometry:
    initial: np.ndarray
    table: np.ndarray

    @classmethod
    def learn(cls, images, seed, *, table=None):
        if table is None:
            table = weights(images, seed)
        centers = candidates(average(images, table))
        if len(centers) < 2:
            return None
        return cls(centers, table)

    def refine(self, images, *, borders=False):
        return refine(images, self.table, self.initial, borders=borders)
