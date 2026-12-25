"""Estimate a vacant region from unordered visible peaks and normal appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import pdist
from torch import nn
from torch.nn import functional as F

from .area_landmarks import features, thumbnail
from .landmark_targets import correspondence
from .set_completion import SetCompletion, hide_one


def descriptors(image):
    return features(thumbnail(image))


def learn_field(images, points, radius, seed):
    data = np.stack([descriptors(im) for im in images])
    h, w = data.shape[1:3]
    rng = np.random.default_rng(seed)
    scaled = points * np.array([w / images.shape[2], h / images.shape[1]])
    samples = []
    for field, row in zip(data, scaled, strict=True):
        near = (
            row[rng.integers(len(row), size=384)]
            + rng.normal(size=(384, 2)) * radius * 0.45
        )
        x, y = np.int32(near.clip([0, 0], [w - 1, h - 1])).T
        background = field[rng.integers(h, size=384), rng.integers(w, size=384)]
        samples.append(np.stack([background, field[y, x]]))
    x = torch.tensor(np.concatenate(samples, axis=1))
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            logits = net(x[:, torch.randint(x.shape[1], (512,))])
            loss = F.softplus(logits[0]).mean() + F.softplus(-logits[1]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()

    @torch.no_grad()
    def score(batch):
        return net((torch.tensor(batch) - mean) / scale).sigmoid().numpy()[..., 0]

    return score, np.concatenate([score(batch) for batch in np.array_split(data, 10)])


def connected(field, level, coords):
    _, labels = cv.connectedComponents(np.uint8(field > level))
    if not labels.any():
        return None
    distance = np.linalg.norm(coords, axis=2)
    index = labels.flat[np.where(labels, distance, np.inf).argmin()]
    return labels == index


def ownership(shape, center, visible):
    """Keep the part of a broad vacancy closer to the prediction than to any survivor."""
    y, x = np.ogrid[: shape[0], : shape[1]]

    def squared(point):
        return (x - point[0]) ** 2 + (y - point[1]) ** 2

    distance = squared(center)
    keep = np.ones(shape, bool)
    for point in visible:
        keep &= distance < squared(point)
    return keep


@dataclass
class Vacancy:
    completion: SetCompletion
    score: object
    masks: list
    coords: np.ndarray
    scale: np.ndarray
    threshold: float
    limit: float = 0.0
    owner: nn.Module | None = None

    @classmethod
    def learn(
        cls,
        images,
        validation,
        train_rows,
        check_rows,
        radius,
        seed,
        *,
        learn_owner=False,
    ):
        points = train_rows[:, :-1, :2]
        low = np.quantile(train_rows[:, -2, 2], 0.1)
        high = np.quantile(train_rows[:, -1, 2], 0.9)
        if points.shape[1] < 2 or not np.isfinite([low, high]).all() or low <= high:
            return None
        net = SetCompletion.fit(points, seed)
        visible, target = hide_one(check_rows[:, :-1, :2])
        baseline = points.mean((0, 1))
        if np.mean((net.predict(visible) - target) ** 2) >= np.mean(
            (baseline - target) ** 2
        ):
            return None
        half = round(0.7 * pdist(net.centers.numpy()).min())
        if half < 2:
            return None
        score, fields = learn_field(images, points, radius, seed)
        scale = np.array(fields.shape[1:][::-1]) / images.shape[1:3][::-1]
        y, x = np.mgrid[-half : half + 1 : 2, -half : half + 1 : 2]
        coords = np.dstack([x, y])
        ordered = correspondence(points)
        guesses = net.predict(hide_one(ordered)[0]).reshape(ordered.shape)
        masks = []
        for j in range(points.shape[1]):
            # Only the other points determine the origin. The remaining positional
            # uncertainty becomes part of the footprint at inference time.
            aligned = np.stack(
                [
                    cv.remap(
                        f, np.float32((coords + p) * scale - 0.5), None, cv.INTER_LINEAR
                    )
                    for f, p in zip(fields, guesses[:, j], strict=True)
                ]
            )
            field = aligned.mean(0)
            u, v = (
                np.rint((ordered[:, j] - guesses[:, j] + half) * 0.5)
                .astype(int)
                .clip(0, half)
                .T
            )
            level = min(0.5, 0.75 * np.quantile(field[v, u], 0.05))
            mask = connected(field, level, coords)
            if mask is None:
                return None
            masks.append(mask)
        model = cls(net, score, masks, coords, scale, float((low + high) / 2))
        model.limit = min(
            model.observe(im, row)[2]
            for im, row in zip(validation, check_rows, strict=True)
        )
        if learn_owner:
            from .pixel_owner import PixelOwner

            model.owner = PixelOwner.learn(net, ordered, seed)
        return model

    def samples(self, image, row):
        center = self.completion.predict(row[None, :-2, :2])[0]
        role = np.linalg.norm(self.completion.centers.numpy() - center, axis=1).argmin()
        return self.sample_at(image, center, role)

    def sample_at(self, image, center, role):
        mask = self.masks[role]
        grid = np.float32((self.coords + center) * self.scale - 0.5)
        appearance = cv.remap(
            self.score(descriptors(image)), grid, None, cv.INTER_LINEAR
        )
        return center, mask, appearance[mask]

    def observe(self, image, row):
        center, mask, values = self.samples(image, row)
        return center, mask, float(np.quantile(values, 0.95))

    def predict(self, image, row):
        if (row[:, 2] >= self.threshold).sum() != len(self.masks) - 1:
            return None
        center, mask, evidence = self.observe(image, row)
        if evidence >= self.limit:
            return None
        return center, mask

    def project(self, shape, center, mask):
        yy, xx = np.mgrid[: shape[0], : shape[1]]
        grid = np.float32((np.dstack([xx, yy]) - center - self.coords[0, 0]) * 0.5)
        return cv.remap(np.uint8(mask), grid, None, cv.INTER_NEAREST) > 0

    def refine(self, image, row, score):
        """Remove empty space belonging to visible parts from an underfill alarm."""
        from localization_metrics import BIN

        result = self.predict(image, row)
        if result is None:
            return None
        center, footprint = result
        assign = ownership if self.owner is None else self.owner.mask
        owned = assign(score.shape, center, row[:-2, :2])
        overlap = self.project(score.shape, center, footprint) & owned
        if not (overlap & (np.rint(score * 255) >= BIN)).any():
            return None
        # Preserve weaker spatial evidence for ranking outside this slot.
        return np.where(owned, score, np.minimum(score, (BIN - 1) / 255))
