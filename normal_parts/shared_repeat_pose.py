"""Estimate the poses of competing length hypotheses before checking item counts."""

from dataclasses import dataclass
from itertools import combinations

import cv2 as cv
import numpy as np

from . import shared_occupancy_strip as previous
from .shared_roles import partition, probs


@dataclass
class Pose:
    score: float
    origin: np.ndarray
    axis: np.ndarray
    crop: np.ndarray


def hypotheses(gray, origin, model):
    """Fit the entire item separately for each length learned from normal images."""
    angle = np.arange(360) * np.pi / 180
    axes = np.c_[np.cos(angle), np.sin(angle)].astype("f") * model.scale
    sample = previous.sample
    grid = sample(gray, origin, axes[::4], -16, 162, 20, 2).astype("f")
    lengths = model.residue.model
    start = np.full(2, lengths.width, dtype="f")
    result = []
    for end, ref in zip(model.ends, lengths.refs, strict=True):
        stop = end // 2 + 8
        target = sample(ref, start, axes[:1], 0, 178, 20, 2)[0, :, :stop].astype("f")
        area = grid[:, :, :stop]
        area = area - area.mean((1, 2), keepdims=True)
        scores = (area * target).mean((1, 2)) / (area.std((1, 2)) * target.std() + 1)
        idx = scores.argmax() * 4
        selected = axes[(np.arange(-6, 7) + idx) % len(axes)]
        crops = sample(gray, origin, selected, -22, 174, 26, 1)
        tpl = sample(ref, start, axes[:1], 0, end + 16, 16, 1)[0]
        fits = [
            cv.minMaxLoc(cv.matchTemplate(c[:, : end + 28], tpl, cv.TM_CCOEFF_NORMED))
            for c in crops
        ]
        j = np.argmax([r[1] for r in fits])
        _, score, _, (x, y) = fits[j]
        axis = selected[j]
        point = origin + (x - 6) * axis + (y - 10) * np.array([-axis[1], axis[0]])
        result.append(
            Pose(score, point, axis, crops[j, y : y + 33, x : x + 184].copy())
        )
    return result


def texture(crop, start):
    block = crop[6:27, start : start + 40].astype("f")
    spectrum = abs(np.fft.rfft((block - block.mean(1, keepdims=True)) * np.hanning(40)))
    peak = spectrum[:, 8:11].max(1).mean()
    return np.array(
        [
            peak,
            peak / (np.linalg.norm(spectrum, axis=1).mean() + 1),
            block.mean(),
            block.std(),
        ]
    )


@dataclass
class Track:
    poses: list[Pose]
    features: np.ndarray
    best: int

    def choose(self, label):
        pose = self.poses[label]
        return pose if texture(pose.crop, 40)[1] > 0.25 else self.poses[self.best]


def describe(poses, ends):
    core = np.stack([texture(p.crop, 40) for p in poses])
    best = int(core[:, 1].argmax())
    main = core[best]
    if main[1] < 0.28 or main[0] < 50 or max(p.score for p in poses) < 0.65:
        return None
    tail = texture(poses[1].crop, round(np.mean(ends)) - 4)
    return Track(
        poses, np.r_[tail, tail / (main + 1), poses[1].score - poses[0].score], best
    )


def tracks(image, rows, model):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return [
        t
        for r in rows
        if r.quality > 0.55
        and (t := describe(hypotheses(gray, r.origin, model), model.ends)) is not None
    ]


def separate(poses, short, scale):
    """Reject reverse views of one item and weak evidence near the shorter tip."""
    paths = []
    for pose in poses:
        if texture(pose.crop, short - 25)[1] < 0.2:
            return False
        paths.append(pose.origin + np.arange(20, short - 1, 4)[:, None] * pose.axis)
    return all(
        np.linalg.norm(a[:, None] - b, axis=2).min() >= 16.5 * scale
        for a, b in combinations(paths, 2)
    )


def refine(pose, end):
    # Fit a centerline to the relative strength of repeating texture across the shaft.
    frames = np.lib.stride_tricks.sliding_window_view(pose.crop.astype("f"), 32, axis=1)
    xs = np.arange(20, end - 15, 8)
    block = frames[:, xs]
    fft = abs(np.fft.rfft((block - block.mean(2, keepdims=True)) * np.hanning(32)))
    power = fft[:, :, 6:9].max(2)
    weights = (power / (1 + np.linalg.norm(fft, axis=2))) ** 2
    ys = (weights * np.arange(-16, 17)[:, None]).sum(0) / (weights.sum(0) + 1e-6)
    slope, intercept = np.polyfit(xs, ys, 1)
    u = pose.axis
    v = np.array([-u[1], u[0]])
    return pose.origin + intercept * v, (u + slope * v) / np.hypot(1, slope)


def paint(poses, labels, ends, shape, adjust=True):
    mask = np.zeros(shape, "B")
    repeated = np.bincount(labels).argmax()
    for pose, label in zip(poses, labels, strict=True):
        if label != repeated:
            continue
        q, u = refine(pose, ends[label]) if adjust else (pose.origin, pose.axis)
        frame = np.stack([u, [-u[1], u[0]]])
        spans = (
            [(-16, 16, 17), (16, ends[label], 12)] if len(poses) == 3 else [(*ends, 12)]
        )
        for x, y, r in spans:
            coords = np.array([[x, -r], [x, r], [y, r], [y, -r]]) @ frame + q
            cv.fillConvexPoly(mask, np.rint(coords).astype("i"), 1)
    return mask > 0


@dataclass
class Repeat:
    model: previous.Shortfall
    net: tuple
    long: int
    limit: float

    @classmethod
    def learn(cls, occupancy, images, valid, seed):
        if occupancy is None or not len(valid):
            return None
        model = occupancy.model
        # The normalized crops must contain a complete reference and a tail window.
        if not 75 < model.ends[0] < model.ends[1] <= 162 or sum(model.ends) > 296:
            return None
        groups = [
            tracks(im, previous.strips(im, model), model) for im in [*images, *valid]
        ]
        return cls.fit(model, groups, len(images), seed)

    @classmethod
    def fit(cls, model, groups, n, seed):
        pairs = [[t.features for t in group] for group in groups[:n] if len(group) == 2]
        if len(pairs) < 8:
            return None
        x = np.stack(pairs)
        strong = x[:, :, 1] > 0.4
        if not strong.any():
            return None
        net = partition(x, 2, seed)
        long = int(probs(net, x)[strong].mean(0).argmax())
        check = cls(model, net, long, 0.999)
        for group in groups:
            if len(group) in (2, 3):
                labels, confidence = check.labels(group)
                if check.candidates(group, labels):
                    check.limit = max(check.limit, confidence)
        return check

    def labels(self, group):
        scores = probs(self.net, np.stack([t.features for t in group]))
        return (scores.argmax(1) == self.long).astype(int), float(scores.max(1).min())

    def candidates(self, group, labels, verify=True):
        if np.bincount(labels).max() != 2:
            return []
        poses = [t.choose(label) for t, label in zip(group, labels, strict=True)]
        if verify and not separate(poses, self.model.ends[0], self.model.scale):
            return []
        return poses

    def decide(self, group, prior):
        out = dict.fromkeys(
            ("prior", "direct", "unchecked", "aligned", "pair", "extra", "joint"), prior
        )
        if len(group) not in (2, 3):
            return out
        ends = self.model.ends
        direct = np.array([int(t.features[1] > 0.25) for t in group])
        if poses := self.candidates(group, direct):
            out["direct"] = paint(poses, direct, ends, prior.shape)
        labels, confidence = self.labels(group)
        if confidence <= self.limit:
            return out
        if poses := self.candidates(group, labels, False):
            out["unchecked"] = paint(poses, labels, ends, prior.shape)
            if separate(poses, ends[0], self.model.scale):
                out["aligned"] = paint(poses, labels, ends, prior.shape, False)
                out["joint"] = out["unchecked"]
                out["pair" if len(group) == 2 else "extra"] = out["joint"]
        return out

    def options(self, image, prior):
        rows = previous.strips(image, self.model)
        return self.decide(tracks(image, rows, self.model), prior)


@dataclass
class Inspector:
    base: previous.Inspector
    repeat: Repeat | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Repeat.learn(base.occupancy, images, valid, seed))

    def predict(self, image):
        if self.repeat is None:
            return self.base.predict(image)
        # Reuse the same image evidence for the earlier occupancy decision.
        prior = self.base.base.predict(image)
        rows = previous.strips(image, self.repeat.model)
        prior = self.base.occupancy.decide(rows, prior)["joint"]
        return self.repeat.decide(tracks(image, rows, self.repeat.model), prior)[
            "joint"
        ]
