"""Discover separated supports, their repeated features and connecting material."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.spatial.distance import cdist
from torch import nn

from .completion import CompletionNet
from .consensus import AlignedParts
from .context import ContextNet
from .discontinuity import SurfaceNet
from .layout import Anchors, chroma
from .palette import lookup_labels
from .position import PathNet, PositionNet, probes
from .shared_size import sizes
from .strip import StripNet


def supports(im, level, radius):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    d = cv.distanceTransform(np.uint8(g > level), cv.DIST_L2, 5)
    regions = np.uint8(d > radius)
    out = []
    for c in cv.findContours(regions, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        (x, y), (w, h), ang = cv.minAreaRect(c)
        if min(w, h) < 0.8 * radius or cv.contourArea(c) < 2 * radius**2:
            continue
        if abs(ang) > 45:
            w, h, ang = h, w, ang - np.sign(ang) * 90
        out.append([x, y, w + 2 * radius, h + 2 * radius, ang])
    return np.asarray(sorted(out)).reshape(-1, 5)


def basis(box):
    a = np.deg2rad(box[4])
    return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def rectangle(score, box, value):
    x, y, w, h, ang = map(float, box)
    pts = cv.boxPoints(((x, y), (w, h), ang))
    cv.fillConvexPoly(score, np.rint(pts).astype("i"), value)


def modes(values):
    """Earlier height-gap heuristic retained for controlled comparisons."""
    values = np.sort(values)
    clusters = np.split(
        values, np.flatnonzero(np.diff(values) > np.median(values) * 0.09) + 1
    )
    return np.array([np.median(g) for g in clusters if len(g) > 0.05 * len(values)])


def band(im, bounds, threshold):
    l, r = bounds
    patch = im[:, l:r]
    mask = chroma(patch) > threshold
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    if np.median(mask.sum(0)) < 2:
        mask = gray > 236
    _n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    valid = stats[:, 2] > 0.09 * (r - l)
    valid[0] = False
    mask = valid[labels]
    color = np.median(patch[mask], 0) if mask.any() else np.zeros(3)
    return mask, color


def sample_strip(patch, mask, color, radius):
    x = np.arange(mask.shape[1])
    y, j = np.where(mask)
    close = np.linalg.norm(patch[y, j] - color, axis=1) < 100
    weights = np.bincount(j[close], minlength=len(x))
    valid = weights > radius
    if valid.sum() < 2:
        return None
    sums = np.bincount(j[close], weights=y[close], minlength=len(x))
    path = np.interp(x, x[valid], sums[valid] / weights[valid])
    path = median_filter(path, size=2 * radius + 1)
    rows = np.rint(path).astype(int)[:, None] + np.arange(-radius, radius + 1)
    rows = rows.clip(0, patch.shape[0] - 1)
    return path, np.float32(patch[rows, x[:, None]]) / 255


class Ribbon(nn.Module):
    """Predict the normal cross-section given a strip's observed global color."""

    def __init__(self, radius):
        super().__init__()
        self.radius = radius
        self.net = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, (2 * radius + 1) * 3)
        )

    def sample(self, patch, mask, color):
        return sample_strip(patch, mask, color, self.radius)

    @classmethod
    def learn(cls, examples, thickness, seed):
        torch.manual_seed(seed)
        model = cls(max(2, round(thickness * 0.4)))
        codes = []
        targets = []
        for patch, mask, color in examples:
            sample = model.sample(patch, mask, color)
            if sample is not None:
                codes.append(color / 255)
                targets.append(np.median(sample[1], 0).flatten())
        x = torch.tensor(np.float32(codes))
        y = torch.tensor(np.float32(targets))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        for _ in range(250):
            loss = (model.net(x) - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def residual(self, patch, mask, color):
        sample = self.sample(patch, mask, color)
        if sample is None:
            return None
        path, obs = sample
        expected = (
            self.net(torch.tensor(np.float32(color / 255))).numpy().reshape(-1, 3)
        )
        delta = np.linalg.norm(obs - expected, axis=2).mean(1)
        loss = cv.blur(delta[None], (2 * self.radius + 1, 1))[0]
        border = self.radius * 4
        loss[:border] = loss[-border:] = 0
        return path, loss

    def calibrate(self, examples):
        errors = [self.residual(*ex) for ex in examples]
        # Quantization noise must not join disconnected regions on uniform strips.
        self.limit = max(
            2 / 255,
            np.quantile([r[1].max() for r in errors if r is not None], 0.98) * 1.1,
        )

    def localize(self, patch, mask, color, score):
        sample = self.residual(patch, mask, color)
        if sample is None:
            return False
        path, loss = sample
        if loss.max() <= self.limit:
            return False
        x = np.flatnonzero(loss > self.limit * 0.6)
        for group in np.split(x, np.where(np.diff(x) > 1)[0] + 1):
            if loss[group].max() <= self.limit:
                continue
            pts = np.rint(np.stack([group, path[group]], 1)).astype("i")
            cv.polylines(score, [pts], False, 0.95, 2 * self.radius)
        return bool(score.any())


class LinkedLayout:
    def example(self, im, b):
        l, r = self.span(b)
        return im[:, l:r], *band(im, (l, r), self.threshold)

    def detect(self, im):
        return supports(im, self.level, self.radius)

    def span(self, b):
        return int(b[0, 0] + self.width * 0.52), int(b[1, 0] - self.width * 0.52)

    def offsets(self, im, b):
        return probes(im, b, self.width, self.threshold, self.position.index)[:, 0]

    def codes(self, b, color):
        types = abs(b[:, 3:4] - self.heights).argmin(1)
        appearance = np.linalg.norm(self.colors - color, axis=1).argmin()
        return np.eye(len(self.heights))[np.r_[types, appearance]]

    def arrangement(self, codes, offsets):
        """Count discovered regions on either side of the observed attachment."""
        parts = []
        for kind, offset in zip(codes[:2].argmax(1), offsets):
            positions = self.centers[kind]
            nearest = int(abs(positions - offset).argmin())
            parts.append(np.array([nearest, len(positions) - 1 - nearest]))
        return [*parts, codes[2]]

    def learn_arrangements(self, codes, offsets, seed):
        self.centers = [
            np.sort(
                [np.where(core)[0].mean() - self.parts.radius for core in model.cores]
            )
            for model in self.parts.models
        ]
        gaps = [np.diff(c) for c in self.centers if len(c) > 1]
        self.spacing = float(np.median(np.concatenate(gaps))) if gaps else self.pitch
        samples = [
            self.arrangement(code, offset)
            for code, offset in zip(codes, offsets)
            if np.isfinite(offset).all()
        ]
        self.completion = (
            CompletionNet.fit([np.stack(group) for group in zip(*samples)], seed)
            if samples
            else None
        )

    def incompatible(self, boxes, codes, offsets, score):
        if self.completion is None or not np.isfinite(offsets).all():
            return
        parts = self.arrangement(codes, offsets)
        alternatives = self.completion.alternatives(parts)[:, :4].reshape(-1, 2, 2)
        for index, box in enumerate(boxes):
            _, v = basis(box)
            observed = parts[index]
            extent = (observed.sum() + 1) * self.spacing / 2
            # Each explanation contributes only the region it would change.
            for delta in np.unique(alternatives[:, index] - observed, axis=0):
                for sign, change in zip((-1, 1), delta):
                    if change:
                        center = box[:2] + v * sign * (
                            extent + change * self.spacing / 2
                        )
                        rectangle(
                            score,
                            [*center, box[2], abs(change) * self.spacing, box[4]],
                            0.95,
                        )

    @classmethod
    def learn(cls, normal, anchor, centers, seed, *, straight_strip=False):
        self = cls()
        if len(centers) != 2:
            return None
        # The dominant separation of the discovered instances determines the
        # sampling axis. Keep interpolation out of the right-angle transform.
        dx, dy = np.abs(centers[0] - centers[1])
        self.vertical = bool(dy > dx)
        if self.vertical:
            normal = np.rot90(normal, axes=(1, 2)).copy()
            # Sample palette training pairs in the same frame used by the local masks.
            found = Anchors.learn(normal, seed)
            if found is None:
                return None
            anchor, centers = found
        if anchor.shared is None or anchor.shared.count < 2 or len(centers) != 2:
            return None
        self.level = round(anchor.level * 0.37)
        self.threshold = round(anchor.level * 0.54)
        self.radius = round(min(normal.shape[1:3]) * 0.044)
        rows = [self.detect(im) for im in normal]
        ids = [i for i, b in enumerate(rows) if len(b) == len(centers)]
        if len(ids) < 0.95 * len(rows):
            return None
        boxes = np.stack([rows[i] for i in ids])
        self.width = float(np.median(boxes[:, :, 2]))
        # Infer the height prototypes from the shared size code, without
        # specifying the number or relative spacing of the variants.
        observations = []
        heights = []
        # Detections are ordered by x, while the palette uses matching order.
        order = np.argsort(np.argsort(centers[:, 0]))
        for i in ids:
            mask = lookup_labels(normal[i], anchor.membership)
            area = sizes(mask, anchor.window, centers)
            if area is not None:
                observations.append(area)
                heights.append(rows[i][order, 3])
        if not observations:
            return None
        self.heights = anchor.shared.prototypes(observations, np.asarray(heights))
        if self.heights is None or np.any(np.diff(self.heights) <= 0):
            return None
        self.pitch = float(np.min(np.diff(self.heights)))
        self.boxes = [
            [round(x - w / 2), round(y - h / 2), round(w), round(h)]
            for x, y, w, h, _ in np.median(boxes, 0)
        ]
        if self.vertical:
            self.boxes = [
                [normal.shape[1] - y - h, x, h, w] for x, y, w, h in self.boxes
            ]
        gaps = np.diff(boxes[:, :, 0], axis=1)
        self.min_gap = float(gaps.min() * 0.9)
        if self.min_gap < self.width * 1.35:
            return None
        observations = [
            band(normal[i], self.span(rows[i]), self.threshold) for i in ids
        ]
        colors = np.stack([m[1] for m in observations])
        labels = abs(boxes[:, 0, 3:4] - self.heights).argmin(1)
        if len(np.unique(labels)) != len(self.heights):
            return None
        self.colors = np.stack(
            [np.median(colors[labels == i], 0) for i in range(len(self.heights))]
        )
        self.thickness = np.median([m.sum() / m.shape[1] for m, _ in observations])
        self.parts = AlignedParts.learn(
            (normal[i] for i in ids), boxes, self.heights, self.width, anchor.membership
        )
        if self.parts is None:
            return None
        self.ribbon = Ribbon.learn(
            (
                (normal[i][:, slice(*self.span(rows[i]))], mask, c)
                for i, (mask, c) in zip(ids, observations)
            ),
            self.thickness,
            seed,
        )
        codes = np.stack([self.codes(b, c) for b, c in zip(boxes, colors)])
        self.context = ContextNet.fit(codes, seed)
        candidates = np.stack(
            [probes(normal[i], rows[i], self.width, self.threshold) for i in ids]
        )
        self.position = PositionNet.learn(candidates, seed)
        self.learn_arrangements(codes, candidates[:, :, self.position.index], seed)
        self.paths = PathNet.learn(
            boxes,
            candidates[:, :, self.position.index],
            (mask for mask, _ in observations),
            self.width,
            seed,
        )
        self.straight_strip = straight_strip
        self.strip = StripNet.learn(
            seed, list(self.strips(self.example(normal[i], rows[i]) for i in ids))
        )
        self.surface = SurfaceNet.learn(normal, seed)
        return self

    def strip_sample(self, patch, mask, color):
        sample = self.ribbon.sample(patch, mask, color)
        if sample is None:
            return None
        path, obs = sample
        if not self.straight_strip:
            return path, np.rint(obs * 255).astype("uint8")
        # Control only the segmentation frame. Preserve the earlier alarms,
        # endpoints, measured width and network training procedure.
        chord = np.linspace(path[0], path[-1], len(path))
        offsets = np.arange(obs.shape[1]) - obs.shape[1] // 2
        rows = np.rint(chord).astype(int)[:, None] + offsets
        return chord, patch[rows.clip(0, len(patch) - 1), np.arange(len(path))[:, None]]

    def strips(self, examples):
        for example in examples:
            sample = self.strip_sample(*example)
            if sample is not None:
                yield sample[1]

    def calibrate(self, validation):
        if self.vertical:
            validation = np.rot90(validation, axes=(1, 2)).copy()
        self.surface.calibrate(validation)
        pairs = [(im, self.detect(im)) for im in validation]
        pairs = [(im, b) for im, b in pairs if len(b) == 2]
        self.parts.calibrate(pairs)
        self.position.calibrate(self.offsets(im, b) for im, b in pairs)
        samples = np.stack(
            [band(im, self.span(b), self.threshold)[1] for im, b in pairs]
        )
        self.ribbon.calibrate(self.example(im, b) for im, b in pairs)
        if self.strip is not None:
            self.strip.calibrate(self.strips(self.example(im, b) for im, b in pairs))
        peaks = [self.residual(im, b)[0] for im, b in pairs]
        self.residual_limit = max(peaks) * 1.35
        self.color_limit = cdist(samples, self.colors).min(1).max() * 1.5

    def residual(self, image, boxes):
        """Locate coherent material outside the learned support footprints."""
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        d = cv.distanceTransform(np.uint8(gray > self.level), cv.DIST_L2, 5)
        for box in boxes:
            rectangle(d, box * [1, 1, 1.08, 1.09, 1], 0)
        radius = round(self.thickness * 0.65)
        size = 2 * radius + 3
        density = cv.blur(np.float32(d > radius), (size, size))
        edge = self.radius
        density[:edge] = density[-edge:] = 0
        density[:, :edge] = density[:, -edge:] = 0
        _, peak, _, (x, y) = cv.minMaxLoc(density)
        return peak, d, x, y, radius

    def local(self, observations, boxes, score):
        for box, (model, mask, matrix, _) in zip(boxes, observations):
            missing = np.array([mask[core].mean() < 0.5 for core in model.cores])
            if missing.all():
                rectangle(score, box * [1, 1, 0.95, 0.94, 1], 0.96)
                return ["appearance"]
            if missing.any():
                for x, y, w, h in np.array(model.regions)[missing]:
                    center = matrix @ np.array([x + (w - 1) / 2, y + (h - 1) / 2, 1])
                    rectangle(score, [*center, w, h, box[4]], 0.96)
                return ["local_appearance"]
        for box, (model, mask, _, _) in zip(boxes, observations):
            if model.gap(mask) > model.gap_limit:
                rectangle(score, box * [1, 1, 0.97, 0.94, 1], 0.95)
                return ["split_support"]
        return []

    def predict(self, image, relations=True):
        if self.vertical:
            score, events = self._predict(
                cv.rotate(image, cv.ROTATE_90_COUNTERCLOCKWISE), relations
            )
            return cv.rotate(score, cv.ROTATE_90_CLOCKWISE), events
        return self._predict(image, relations)

    def _predict(self, image, relations):
        score = np.zeros(image.shape[:2], "f")
        b = self.detect(image)
        if len(b) == 0:
            score.fill(0.95)
            return score, ["empty"]
        if len(b) == 1:
            box = b[0].copy()
            sign = 1 if box[0] < image.shape[1] / 2 else -1
            ch = chroma(image)
            _, labels, stats, _ = cv.connectedComponentsWithStats(
                np.uint8(ch > self.threshold)
            )
            valid = stats[:, 2] > self.width * 0.2
            valid[0] = False
            y, x = np.where(valid[labels])
            if len(x):
                tip = np.percentile(x, 99.9 if sign > 0 else 0.1)
                other = box.copy()
                other[0] = image.shape[1] - box[0]
                pair = [box, other] if sign > 0 else [other, box]
                offset = self.offsets(image, np.stack(pair))[int(sign < 0)]
                box[0] = tip - sign * self.width * 0.12
                box[1] = np.median(y[abs(x - tip) < self.width * 0.1]) - np.nan_to_num(
                    offset
                )
            else:
                box[0] = image.shape[1] - box[0]
            rectangle(score, box, 0.95)
            return score, ["missing_support"]
        if len(b) > 2:
            for box in b[1:-1]:
                rectangle(score, box * [1, 1, 0.95, 0.94, 1], 0.96)
            return score, ["surplus_support"]
        if b[1, 0] - b[0, 0] < self.min_gap:
            score.fill(0.95)
            return score, ["spacing"]
        observations = list(self.parts.observe(image, b))
        events = self.local(observations, b, score)
        if events:
            return score, events
        l, r = self.span(b)
        mask, color = band(image, (l, r), self.threshold)
        width = mask.sum() / (r - l)
        if width < self.thickness * 0.3:
            lines = [
                (int(x + sign * self.width * 0.48), int(y + dy * h * 0.43))
                for (x, y, w, h, ang), sign, dy in [
                    (b[0], 1, -1),
                    (b[1], -1, -1),
                    (b[1], -1, 1),
                    (b[0], 1, 1),
                ]
            ]
            cv.fillConvexPoly(score, np.int32(lines), 0.95)
            return score, ["missing_link"]

        def highlight():
            score[:, l:r] = (
                cv.dilate(mask.astype("uint8"), np.ones((3, 5), "uint8")) * 0.95
            )

        # A complete connection already accounts for the required material.
        # A separate partial strip should not implicate the full connection.
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
        spans = stats[:, cv.CC_STAT_WIDTH] / (r - l)
        complete = spans > 0.95
        complete[0] = False
        loose = (spans < 0.9) & (stats[:, cv.CC_STAT_AREA] > self.thickness**2 * 2)
        if complete.sum() == 1 and loose.any():
            score[:, l:r] = loose[labels] * 0.95
            return score, ["detached_material"]
        if width > 1.55 * self.thickness:
            highlight()
            return score, ["surplus_link"]
        if np.linalg.norm(self.colors - color, axis=1).min() > self.color_limit:
            highlight()
            return score, ["link_appearance"]
        codes = self.codes(b, color)
        errors = self.context.deviations(codes[None])[0]
        if relations and errors.max() > 1:
            self.incompatible(b, codes, self.offsets(image, b), score)
            highlight()
            return score, ["incompatible"]
        peak, d, x, y, radius = self.residual(image, b)
        if peak > self.residual_limit:
            nearby = cv.dilate(
                np.uint8(d > radius),
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2),
            )
            _, labels = cv.connectedComponents(nearby)
            if labels[y, x]:
                points = cv.findNonZero(np.uint8(labels == labels[y, x]))
                cv.fillConvexPoly(score, cv.convexHull(points), 0.95)
                return score, ["unexplained_material"]
        offsets = self.offsets(image, b)
        if (
            relations
            and self.paths is not None
            and self.position.score(offsets) > self.position.limit
        ):
            self.paths.localize(score, (l, r), b, offsets, self.thickness)
            return score, ["displaced"]
        if self.ribbon.localize(image[:, l:r], mask, color, score[:, l:r]):
            return score, ["interruption"]
        damage = self.surface.predict(image)
        if damage.any():
            return damage, ["surface_damage"]
        if self.parts.damage(observations, score):
            return score, ["part_damage"]
        if self.strip is not None:
            sample = self.strip_sample(image[:, l:r], mask, color)
            if sample is not None:
                path, pixels = sample
                if self.strip.localize(path, pixels, score[:, l:r]):
                    return score, ["strip_damage"]
        return score, []
