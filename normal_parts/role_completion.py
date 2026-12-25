"""Predict a missing position from the visible patches and their relative geometry."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from torch import nn
from torch.nn import functional as F

from .landmark_targets import correspondence
from .layout_prediction import LayoutPrediction
from .relative_completion import RelativeCompletion, calibrate
from .set_completion import hide_one


def patch_radius(train, radius, long_edge):
    spacing = np.median([pdist(row).min() for row in train])
    return max(4, round(min(radius * long_edge / 96, spacing * 0.33)))


def patches(image, points, radius):
    """Sample each local view independently of all other detections."""
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(image, (2 * radius, 2 * radius), tuple(point)),
                (8, 8),
                interpolation=cv.INTER_AREA,
            ).ravel()
            for point in points
        ]
    )


def hypotheses(visible, centers, spread):
    """Match the visible constellation with each possible incomplete template."""
    k = len(centers)
    centered = visible - visible.mean(1, keepdims=True)
    matches = []
    for missing in range(k):
        keep = np.flatnonzero(np.arange(k) != missing)
        target = centers[keep] - centers[keep].mean(0)
        cost = ((centered[:, :, None] - target) ** 2).sum(-1)
        matches.append([keep[linear_sum_assignment(row)[1]] for row in cost])
    ids = np.stack(matches, 1)
    assigned = centers[ids]
    residual = centered[:, None] - (assigned - assigned.mean(2, keepdims=True))
    distance = np.linalg.norm(residual / spread[ids], axis=-1)
    return torch.as_tensor(ids), torch.as_tensor(distance, dtype=torch.float32)


class RoleNet(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(192, 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, count)
        )
        self.energy = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, views, ids, distance):
        roles = self.encoder(views)
        assigned = roles.log_softmax(-1).transpose(1, 2).gather(1, ids)
        score = self.energy(torch.stack([assigned, distance], -1))
        return score.squeeze(-1).sum(-1), roles


@dataclass
class RoleCompletion:
    centers: np.ndarray
    spread: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    net: RoleNet
    appearance: bool

    def inputs(self, visible, views):
        if (
            visible.ndim != 3
            or visible.shape[1:] != (len(self.centers) - 1, 2)
            or views.shape != (*visible.shape[:2], 192)
            or not len(visible)
            or not np.isfinite(visible).all()
            or not np.isfinite(views).all()
        ):
            raise ValueError(
                "Expected one patch per visible point and one missing point"
            )
        x = torch.as_tensor((views - self.mean) / self.scale, dtype=torch.float32)
        if not self.appearance:
            x.zero_()
        return x, *hypotheses(visible, self.centers, self.spread)

    @classmethod
    def fit(cls, points, views, seed, *, steps=400, appearance=True):
        if (
            points.ndim != 3
            or points.shape[-1] != 2
            or points.shape[1] < 2
            or len(points) < 2
            or views.shape != (*points.shape[:2], 192)
            or not np.isfinite(points).all()
            or not np.isfinite(views).all()
        ):
            raise ValueError("Expected complete normal landmark sets and their patches")
        ordered = correspondence(points)
        centers = ordered.mean(0)
        # Match only to generate targets. Never use the complete-set assignment
        # as an input when the network is asked to infer the missing role.
        labels = np.stack(
            [
                linear_sum_assignment(((p[:, None] - q) ** 2).sum(-1))[1]
                for p, q in zip(points, ordered, strict=True)
            ]
        )
        visible, missing = hide_one(labels[..., None])
        known = torch.as_tensor(visible.squeeze(-1))
        target = torch.as_tensor(missing.ravel())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = RoleNet(len(centers))
            model = cls(
                centers,
                ordered.std(0).clip(1),
                views.mean((0, 1)),
                views.std((0, 1)).clip(5),
                net,
                appearance,
            )
            data = model.inputs(hide_one(points)[0], hide_one(views)[0])
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                idx = torch.randint(len(target), (128,))
                score, observed = net(*(v[idx] for v in data))
                loss = F.cross_entropy(score, target[idx]) + F.cross_entropy(
                    observed.flatten(0, 1), known[idx].flatten()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        net.eval()
        return model

    @torch.no_grad()
    def locate(self, visible, views):
        """Return the expected location and the most probable missing role."""
        scores, _ = self.net(*self.inputs(visible, views))
        k = len(self.centers)
        offsets = (self.centers - self.centers.mean(0)) * k / (k - 1)
        center = visible.mean(1) + scores.softmax(1).numpy() @ offsets
        return center, scores.argmax(1).numpy()

    def predict(self, visible, views):
        return self.locate(visible, views)[0]


def select(prior, validation_error):
    """Use only the normal calibration evidence to decide whether to switch."""
    return prior["moved"] and validation_error < prior["validation"][prior["selected"]]


@dataclass
class RolePolicy:
    """Calibrate once, then supply one fewer point and patch per observation."""

    coordinates: LayoutPrediction
    relative: RelativeCompletion
    visual: RoleCompletion
    baseline: dict
    use_visual: bool

    @classmethod
    def calibrate(cls, coordinates, visual, train, validation, error):
        relative = RelativeCompletion(coordinates.slots, train, validation)
        baseline = calibrate(coordinates, relative, train, validation)
        return cls(coordinates, relative, visual, baseline, select(baseline, error))

    @classmethod
    def fit(cls, train, train_views, validation, validation_views, seed):
        visual = RoleCompletion.fit(train, train_views, seed)
        coordinates = LayoutPrediction.fit(train, seed)
        visible, target = hide_one(validation)
        prediction = visual.predict(visible, hide_one(validation_views)[0])
        error = float(np.sqrt(np.mean(np.sum((prediction - target) ** 2, axis=1))))
        return cls.calibrate(coordinates, visual, train, validation, error)

    def predict_coordinates(self, visible):
        method = self.baseline["selected"]
        if method == "mean":
            return np.broadcast_to(self.coordinates.mean, (len(visible), 2))
        if method == "relative":
            return self.relative.predict(visible)
        return getattr(self.coordinates, method).predict(visible)

    def predict(self, visible, views):
        if self.use_visual:
            return self.visual.predict(visible, views)
        return self.predict_coordinates(visible)
