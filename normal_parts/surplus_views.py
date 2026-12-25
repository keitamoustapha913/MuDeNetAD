"""Recognize surplus copies of freely moving parts in aligned landmark views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .nested import CountNet
from .paired_extent import adjust, aligned
from .paired_profiles import profiles


def silhouette(views):
    """Estimate the common visible support without an annotated outline."""
    median = np.median(views, axis=0).astype("uint8")
    _, mask = cv.threshold(median, 0, 1, cv.THRESH_OTSU)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    return np.uint8(labels == 1 + stats[1:, 4].argmax())


def continuity(views, box):
    """Weakest sustained response across the region shared by all types."""
    x, y, w, h = box
    band = views[:, y : y + h, x : x + round(w * 0.9)].max(1).astype("f")
    return cv.blur(band, (max(1, round(w / 9)), 1)).min(1)


def excess(labels, expected):
    counts = np.bincount(labels, minlength=len(expected))
    if (counts < expected).any() or (counts - expected).sum() != 1:
        return None
    return (counts > expected)[labels]


def project(grid, template, shape):
    h, w = template.shape
    src = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
    dst = np.float32([grid[0, 0], grid[0, -1], grid[-1, 0]])
    transform = cv.getAffineTransform(src, dst)
    return cv.warpAffine(template, transform, shape[::-1], flags=cv.INTER_NEAREST) > 0


class SurplusViews(nn.Module):
    recovery = True

    def __init__(self, expected):
        super().__init__()
        self.expected = expected
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 6)),
            nn.Flatten(),
            nn.Linear(192, len(expected) + 1),
        )

    @staticmethod
    def inputs(views):
        return (
            torch.from_numpy(views.reshape(-1, 1, *views.shape[-2:])).float() / 128 - 1
        )

    def fit(self, views, labels):
        # The spare proposal in each normal image supplies a distractor.
        x = self.inputs(views)
        y = torch.tensor(
            np.column_stack([labels, np.full(len(labels), len(self.expected))]).reshape(
                -1
            )
        )
        opt = torch.optim.AdamW(self.parameters(), lr=0.004)
        for _ in range(300):
            idx = torch.randint(len(y), (48,))
            data = x[idx] + torch.randn(48, 1, 1, 1) * 0.07
            loss = nn.functional.cross_entropy(self.net(data), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def classify(self, views):
        logits = self.net(self.inputs(views)).numpy().reshape(*views.shape[:-2], -1)
        valid = logits[..., :-1]
        return valid.argmax(-1), valid.max(-1) - logits[..., -1]

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        if inventory.fixed or inventory.model.count < 2:
            return None

        def collect(images):
            points = [inventory.model.locate(im)[0] for im in images]
            views = [
                aligned(im, row, inventory.radius)[0]
                for im, row in zip(images, points, strict=True)
            ]
            return np.stack(views), np.stack(points)

        with torch.random.fork_rng(devices=[]):
            train_views, anchors = collect(train)
            codes = profiles(train_views[:, :-1])
            teacher = CountNet.discover(codes, seed)
            if teacher is None:
                return None
            kinds, margin = teacher.identify(codes)
            valid = margin > teacher.limit
            if valid.mean() < 0.75:
                return None
            templates = [
                silhouette(train_views[:, :-1][kinds == j])
                for j in range(len(teacher.expected))
            ]
            if any(t is None for t in templates):
                return None
            core = cv.boundingRect(np.uint8(np.logical_and.reduce(templates)))
            if min(core[2:]) < 2:
                return None
            torch.random.default_generator.manual_seed(seed)
            model = cls(teacher.expected)
            model.fit(train_views[valid], kinds[valid])
        model.eval()
        model.inventory = inventory
        model.anchors = anchors[:, :-1].reshape(-1, 2)
        model.core = core
        model.templates = np.stack(templates)
        model.ends = np.array([np.where(t)[1].max() for t in templates])
        held, _ = collect(validation)
        labels, confidence = model.classify(held)
        counts = np.eye(len(model.expected))[labels[:, :-1]].sum(1)
        model.agreement = float(np.mean((counts == model.expected).all(1)))
        if model.agreement < 0.9:
            return None
        model.limit = max(0.0, float(confidence.min(1).max()))
        positives = held[:, :-1].reshape(-1, *held.shape[-2:])
        model.floor = continuity(positives, core).min()
        return model

    def reorient(self, gray, point):
        """Rank possible directions using the trained appearance classifier."""
        a = np.deg2rad(np.arange(0, 360, 3))
        axes = np.stack([np.cos(a), np.sin(a)], 1)[:, None, None]
        y, x = np.mgrid[-24:25, -10:201:2]
        offsets = x[..., None] * axes + y[..., None] * axes[..., ::-1] * [1, -1]
        grid = point + offsets * (self.inventory.radius / 20)
        coords = grid.reshape(-1, grid.shape[-2], 2).astype("f")
        views = cv.remap(gray, coords, None, cv.INTER_LINEAR).reshape(grid.shape[:-1])
        kinds, margins = self.classify(views)
        valid = (margins > self.limit) & (continuity(views, self.core) >= self.floor)
        if not valid.any():
            return None
        best = np.where(valid, margins, -np.inf).argmax()
        return views[best], grid[best], kinds[best]

    def supported(self, point):
        """Weak proposals need corroboration from nearby normal observations."""
        return (
            np.count_nonzero(
                np.linalg.norm(self.anchors - point, axis=1) <= self.inventory.radius
            )
            >= 2
        )

    def recover(self, image, strong):
        # Only seek another proposal if a complete set has the wrong composition.
        source = self.inventory.model
        if not hasattr(source, "candidates"):
            return None
        views, grid = aligned(image, strong, self.inventory.radius)
        kinds, margin = self.classify(views)
        counts = np.bincount(kinds, minlength=len(self.expected))
        if (
            (counts == self.expected).all()
            or margin.min() <= self.limit
            or continuity(views, self.core).min() < self.floor
        ):
            return None
        candidates, scores = source.candidates(image, 2 * len(strong))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        step = max(1, int(max(image.shape[:2]) / 96))
        shifts = step * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        for point, score in zip(
            candidates[len(strong) :], scores[len(strong) :], strict=True
        ):
            if not np.isfinite(score) or not self.supported(point):
                continue
            # At least two placements must independently restore the missing type.
            confirmations = []
            for shift in shifts:
                pose = self.reorient(gray, point + shift)
                if pose is None:
                    continue
                view, coords, kind = pose
                if counts[kind] >= self.expected[kind]:
                    continue
                result = self.resolve(
                    gray,
                    np.concatenate([views, view[None]]),
                    np.concatenate([grid, coords[None]]),
                    np.append(kinds, kind),
                    np.array([len(strong)]),
                )
                if result is not None:
                    confirmations.append(result)
            if len(confirmations) >= 2:
                agreed = np.logical_and.reduce(confirmations)
                if agreed.any():
                    return agreed
        return None

    def predict(self, image):
        points, scores = self.inventory.model.locate(image)
        if scores[-2] < self.inventory.threshold:
            return None
        if scores[-1] < self.inventory.threshold:
            return self.recover(image, points[:-1]) if self.recovery else None
        views, grid = aligned(image, points, self.inventory.radius)
        kinds, margin = self.classify(views)
        weak = (margin <= self.limit) | (continuity(views, self.core) < self.floor)
        if weak.sum() > 1:
            return None
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if weak.any():
            i = np.flatnonzero(weak)[0]
            replacement = self.reorient(gray, points[i])
            if replacement is None:
                return None
            views[i], grid[i], kinds[i] = replacement
        return self.resolve(gray, views, grid, kinds, weak)

    def resolve(self, gray, views, grid, kinds, weak):
        # A nearby object can skew the initial axis and hide part of a long view.
        refined = adjust(views, grid, self.ends[kinds])
        corrected = np.stack(
            [cv.remap(gray, g.astype("f"), None, cv.INTER_LINEAR) for g in refined]
        )
        labels, confidence = self.classify(corrected)
        if (confidence[weak] <= self.limit).any():
            return None
        active = excess(labels, self.expected)
        if active is None:
            return None
        refined = adjust(views, grid, self.ends[labels])
        masks = np.stack(
            [
                project(g, self.templates[k], gray.shape)
                for g, k in zip(refined, labels, strict=True)
            ]
        )
        if not masks.any((1, 2)).all() or (masks.sum(0) > 1).any():
            return None
        # Allow one cell of uncertainty in the landmark heat map.
        cell = round(max(gray.shape) / 96)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * cell + 1,) * 2)
        return cv.dilate(np.uint8(masks[active].any(0)), kernel) > 0
