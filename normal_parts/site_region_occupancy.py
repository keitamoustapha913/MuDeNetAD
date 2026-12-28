"""Learn expected material coverage around automatically discovered landmarks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .site_crowd import interiorvec, locate
from .site_material_range import Extension, saturation


def offsets(xy, points, radius):
    """Express sample locations relative to their closest detected center."""
    delta = xy[:, None] - points[None, :, :2]
    nearest = (delta * delta).sum(2).argmin(1)
    return (delta[np.arange(len(xy)), nearest] / radius).astype("f")


def largest(roi, visible):
    mask = np.zeros(roi.shape, "B")
    mask[roi] = visible
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return 0, mask > 0
    i = 1 + stats[1:, cv.CC_STAT_AREA].argmax()
    return int(stats[i, cv.CC_STAT_AREA]), labels == i


def thickest(roi, visible):
    """Choose the connected patch with the largest inscribed disk."""
    mask = np.zeros(roi.shape, "B")
    mask[roi] = visible
    if not mask.any():
        return 0.0, mask > 0
    distance = cv.distanceTransform(np.pad(mask, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    _, labels = cv.connectedComponents(mask)
    return float(distance.max()), labels == labels.flat[distance.argmax()]


def fit(delta, occupied, seed):
    x = torch.from_numpy(delta.reshape(-1, 2))
    y = torch.from_numpy(occupied.reshape(-1)).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(2, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(600):
            i = torch.randint(len(x), (1024,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[i]).flatten(), y[i]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@dataclass
class Occupancy:
    roi: np.ndarray
    xy: np.ndarray
    cut: float
    extension: Extension
    net: nn.Module | None
    limit: int = 0
    fallback: str | None = None
    fallback_limit: float = 0.0

    @classmethod
    def learn(cls, mix, train, validation, seed, method):
        if method not in ("radius", "learned", "learned-area", "learned-depth"):
            raise ValueError(f"Unknown occupancy model {method}")
        crowd = mix.crowd
        distance = cv.distanceTransform((~crowd.part).astype("B"), cv.DIST_L2, 5)
        roi = distance[::4, ::4] < crowd.radius / 2
        y, x = np.nonzero(roi)
        xy = np.stack([x, y], -1) * 4
        colors = np.stack([saturation(im)[roi] for im in train])
        cut = cv.threshold(colors.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
        net = None
        if method.startswith("learned"):
            delta = np.stack(
                [offsets(xy, points[:, ::-1], crowd.radius) for points in mix.layouts]
            )
            net = fit(delta, colors > cut, seed)
        result = cls(roi, xy, cut, Extension.learn(mix, train, validation), net)
        locations = locate(crowd.detector, validation)
        result.limit = max(
            result.measure(im, pts[:-1], crowd.radius)[0]
            for im, pts in zip(validation, locations, strict=True)
        )
        if method.startswith("learned-"):
            result.fallback = method.split("-")[1]
            peak = result.limit
            if result.fallback == "depth":
                peak = max(
                    result.measure(im, pts[:-1], crowd.radius, thickest)[0]
                    for im, pts in zip(validation, locations, strict=True)
                )
            result.fallback_limit = 1.5 * peak
        return result

    @torch.no_grad()
    def measure(self, image, points, radius, score=largest):
        delta = offsets(self.xy, points, radius)
        if self.net is None:
            outside = np.linalg.norm(delta, axis=1) > 1
        else:
            outside = self.net(torch.from_numpy(delta)).sigmoid().numpy()[:, 0] < 0.2
        visible = saturation(image)[self.roi] > self.cut
        return score(self.roi, visible & outside)

    def predict(self, mix, image, prior):
        c = mix.crowd
        if self.fallback and not prior.any():
            points = np.column_stack(c.detector.locate(image))
            active = points[points[:, 2] > c.limit]
            if len(active) != mix.layouts.shape[1]:
                return prior
            score = thickest if self.fallback == "depth" else largest
            value, mask = self.measure(image, active, c.radius, score)
            if value <= self.fallback_limit:
                return prior
            return (
                cv.resize(
                    mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
        if not np.array_equal(prior, c.part):
            return prior
        extended = self.extension.proposal(image, prior)
        if extended is not None:
            return extended
        points = np.column_stack(c.detector.locate(image))
        active = points[points[:, 2] > c.limit]
        count = mix.layouts.shape[1]
        if len(active) < count:
            return prior
        if len(active) > count:
            features = interiorvec(image, active, c.radius)
            error = cdist(features / c.scale, c.reference).min(1)
            active = active[np.argsort(error)[:count]]
        area, patch = self.measure(image, active, c.radius)
        if area <= self.limit:
            return prior
        return (
            cv.resize(
                patch.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
