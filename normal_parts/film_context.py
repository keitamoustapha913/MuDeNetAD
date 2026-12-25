"""Learn whether a proposed band continues along the component surface."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .film import Film, candidates, features, patches, project
from .film_layers import blob, overlay, strip
from .film_recovery import Foreground


def measurements(image, poses):
    """Measure signed color changes both locally and over most of the diameter."""
    _, ang, _, i, j, x, y, r = poses.astype(float).T[:, :, None, None, None]
    u = np.linspace(-0.75, 0.75, 97)[None, None, None, :] * r
    v = np.arange(-6, 7)[None, None, :, None]
    v = np.concatenate([i + v, j - v], axis=1)
    c = np.cos(np.deg2rad(ang))
    s = np.sin(np.deg2rad(ang))
    grid = np.stack([x - 0.5 + c * u - s * v, y - 0.5 + s * u + c * v], -1).astype("f")
    wide = (
        cv.remap(
            image,
            grid.reshape(-1, 97, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        .reshape(len(poses), 2, 13, 97, 3)
        .astype("f")
    )
    local = patches(image, poses)
    result = []
    for z in [wide, local]:
        d = z[:, :, 7:10].mean(2) - z[:, :, 3:6].mean(2)
        b, g, red = np.moveaxis(d, -1, 0)
        f = np.stack([b, g, red, b - red, b - g, g - red], -1)
        q = f / (np.abs(f) + 5)
        result.extend([q.mean(2), q.std(2), np.abs(q).mean(2)])
    return np.column_stack(
        [
            poses[:, 0],
            features(local),
            np.concatenate(result, 2).reshape(len(poses), -1),
        ]
    )


def overlaps(poses, truth):
    """Dice against a known synthetic layer. Limit rasterization to its candidate."""
    labels = []
    area = truth.sum()
    for pose in poses:
        x, y, r = pose[5:]
        left, top = max(0, int(x - r - 1)), max(0, int(y - r - 1))
        local = truth[top : int(y + r + 2), left : int(x + r + 2)]
        q = pose.copy()
        q[5] -= left
        q[6] -= top
        mask = project(local.shape, q)
        labels.append(2 * (local & mask).sum() / max(1, mask.sum() + area))
    return np.array(labels)


def observe(image, rows):
    if rows is None:
        return None
    poses = candidates(image, rows)
    if len(poses):
        return measurements(image, poses), poses
    return None


def examples(foreground, train, validation, seed):
    """Select positive proposals by synthetic mask quality, never on a test image."""
    rng = np.random.default_rng(seed)
    other = np.random.default_rng(seed + 1)
    clean, held, positive, negative = [], [], [], []
    for image in train:
        rows = foreground.locate(image)
        if rows is None:
            continue
        real = observe(image, rows)
        if real is not None:
            clean.append(real[0])
        for shape, source, low, high in [
            (strip, rng, 0.06, 0.32),
            (blob, other, 0.08, 0.75),
        ]:
            region = shape(image.shape[:2], rows[source.integers(len(rows))], source)
            altered = overlay(image, region, source.uniform(low, high))
            sample = observe(altered, rows)
            if sample is None:
                continue
            values, poses = sample
            if shape is strip:
                keep = overlaps(poses, region) > 0.75
                if keep.any():
                    positive.append(values[keep])
            else:
                negative.append(values)
    for image in validation:
        real = observe(image, foreground.locate(image))
        if real is not None:
            held.append(real[0])
    if not all([clean, held, positive, negative]):
        return None
    return tuple(np.vstack(group) for group in (clean, held, positive, negative))


@dataclass
class BandScore:
    net: Film
    columns: slice
    limit: float
    positives: int

    @classmethod
    def fit(cls, samples, seed, *, mode="all", distractors=True):
        clean, held, positive, negative = samples
        columns = {"short": slice(0, 37), "all": slice(None), "wide": slice(37, None)}[
            mode
        ]
        normal = np.vstack([clean, negative]) if distractors else clean
        net = Film.fit(None, normal[:, columns], positive[:, columns], seed)
        limit = float(net.score(np.vstack([clean, held])[:, columns].copy()).max())
        return cls(net, columns, limit, len(positive))

    def scores(self, values):
        return self.net.score(values[:, self.columns].copy())

    def predict(self, shape, sample):
        if sample is not None:
            values, poses = sample
            scores = self.scores(values)
            if scores.max() > self.limit:
                return project(shape, poses[scores.argmax()])
        return None

    def report(self):
        return {"positives": self.positives, "limit": self.limit}


VIEWS = ("short", "wide", "all")


def agreement(masks):
    """Require a shared region, then take the pixel majority of the three views."""
    if any(masks.get(k) is None for k in VIEWS):
        return None
    votes = np.sum([masks[k] for k in VIEWS], axis=0)
    majority = votes >= 2
    if not majority.any() or 2 * np.count_nonzero(votes == 3) <= majority.sum():
        return None
    return majority


@dataclass
class SurfaceBand:
    foreground: Foreground
    models: dict

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        foreground = Foreground.learn(inventory, train, seed)
        samples = examples(foreground, train, validation, seed)
        if samples is None:
            return None
        return cls(
            foreground,
            {mode: BandScore.fit(samples, seed, mode=mode) for mode in VIEWS},
        )

    def predict(self, image):
        sample = observe(image, self.foreground.locate(image))
        return agreement(
            {
                key: model.predict(image.shape[:2], sample)
                for key, model in self.models.items()
            }
        )

    def report(self):
        return {key: model.report() for key, model in self.models.items()}
