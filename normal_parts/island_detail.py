"""Find localized loss of expected color along a learned component axis."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .endpoint_surface import transform
from .island_appearance import IslandAppearance, views
from .linked import rectangle, supports


def profile(observed, expected):
    chroma = expected - expected.mean(2, keepdims=True)
    strength = np.linalg.norm(chroma, axis=2)
    transpose = strength.mean(1).std() > strength.mean(0).std()
    loss = (chroma * (expected - observed)).sum(2)
    if transpose:
        strength, loss = strength.T, loss.T
    weights = strength.mean(0)
    columns = np.flatnonzero(weights > weights.max() * 0.2)
    return loss.mean(1), columns, transpose


def region(box, values, columns, transpose):
    rows = np.flatnonzero(values > values.max() * 0.5)
    if not len(columns) or not len(rows) or rows[-1] - rows[0] + 1 > len(values) / 2:
        return None
    left, right = columns[0], columns[-1] + 1
    top, bottom = rows[0], rows[-1] + 1
    points = np.float32(
        [[left, top], [right, top], [right, bottom], [left, bottom]]
    ) / len(values)
    return transform(box, 0, points[:, ::-1] if transpose else points)


def score(values):
    return float(((values[:-1] + values[1:]) / 2).max())


@dataclass
class IslandDetail:
    model: IslandAppearance
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        model = IslandAppearance.learn(train, val, seed)
        if model is None:
            return None
        self = cls(model, {})
        for im in val:
            for _, _, sources in self.observe(im):
                for name, (values, _, _) in sources.items():
                    self.limits[name] = max(self.limits.get(name, 0.0), score(values))
        return self

    @torch.no_grad()
    def observe(self, image):
        level, radius, count = self.model.layout
        boxes = supports(image, level, radius)
        if len(boxes) != count:
            return []
        x = views(image, boxes)
        best = self.model.examples[torch.cdist(x, self.model.examples).argmin(1)]
        recon = self.model.network(x)
        rows = []
        for box, obs, ref, pred in zip(boxes, x, best, recon, strict=True):
            unusual = float((obs - ref).square().mean()) > self.model.limits["nearest"]
            sources = {
                name: profile(
                    obs.numpy().reshape(12, 12, 3), target.numpy().reshape(12, 12, 3)
                )
                for name, target in (("nearest", ref), ("network", pred))
            }
            rows.append((box, unusual, sources))
        return rows

    def masks(self, image):
        out = {}
        for box, unusual, sources in self.observe(image):
            for name, (values, columns, transpose) in sources.items():
                strong = score(values) > self.limits[name]
                if not unusual and not strong:
                    continue
                polygon = region(box, values, columns, transpose) if strong else None
                for mode in ("local", "expand", "adjacent"):
                    if mode == "adjacent" and (polygon is None or not adjacent(values)):
                        continue
                    if not unusual and mode == "local":
                        continue
                    key = f"{name}_{mode}"
                    if key not in out:
                        out[key] = np.zeros(image.shape[:2], np.uint8)
                    if polygon is None:
                        rectangle(out[key], box, 1)
                    else:
                        cv.fillConvexPoly(out[key], np.rint(polygon).astype("i"), 1)
        result = {k: v > 0 for k, v in out.items()}
        chosen = choose(result)
        if chosen is not None:
            result["agreement"] = chosen
        supported = choose(result, "adjacent")
        if supported is not None:
            result["supported"] = supported
        return {k: v for k, v in result.items() if not k.endswith("_adjacent")}


def adjacent(values):
    high = values > 0.5 * values.max()
    return bool((high[1:] & high[:-1]).any())


def choose(masks, mode="expand"):
    if "nearest_local" in masks:
        return masks["nearest_local"]
    a = masks.get("nearest_" + mode)
    b = masks.get("network_" + mode)
    if (
        a is not None
        and b is not None
        and 2 * np.count_nonzero(a & b) > np.count_nonzero(a | b)
    ):
        return a
    return None


@dataclass
class DetailInspector:
    prior: object
    detail: IslandDetail | None

    @classmethod
    def learn(cls, train, val, seed):
        from .color_majority import MajorityInspector

        return cls(
            MajorityInspector.learn(train, val, seed),
            IslandDetail.learn(train, val, seed),
        )

    @property
    def route(self):
        return self.prior.route

    def predict(self, image):
        if self.detail is not None:
            mask = self.detail.masks(image).get("supported")
            if mask is not None:
                return mask
        return self.prior.predict(image)
