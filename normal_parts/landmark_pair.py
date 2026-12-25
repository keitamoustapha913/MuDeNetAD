"""Learn shared variant identity and spatial agreement across three disjoint views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .compatibility import Compatibility
from .continuity import ContinuityNet
from .discovery import appearance_modes, feature_modes
from .shape_support import ShapeSupport


def bins(im):
    x = im.astype("int32") // 32
    return x[..., 0] * 64 + x[..., 1] * 8 + x[..., 2]


def histogram(z):
    return np.bincount(z.ravel(), minlength=512)


def window(z, point, w, h):
    x, y = np.rint(point).astype(int)
    return z[max(0, y - h) : y + h, max(0, x - w) : x + w]


def ordered(points):
    return points[points[:, 0].argsort()]


def frame(shape, centers):
    """Choose one coordinate frame from the normal centers, independent of input order."""
    a, b = ordered(centers)
    angle = np.arctan2(*(b - a)[::-1])
    h, w = shape
    if abs(angle) < np.arctan2(1, w // 32):
        return None, (w, h)
    size = np.ceil(
        np.abs(cv.getRotationMatrix2D((0, 0), np.degrees(angle), 1)[:, :2]) @ [w, h]
    ).astype(int)
    matrix = cv.getRotationMatrix2D((w / 2, h / 2), np.degrees(angle), 1)
    matrix[:, 2] += (size - [w, h]) / 2
    return matrix, tuple(size)


class ViewNet(nn.Module):
    """Predict the shared appearance class from each endpoint independently."""

    def __init__(self, width, count):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, count))

    @classmethod
    def fit(cls, values, labels, seed):
        torch.manual_seed(seed)
        model = cls(values.shape[-1], len(np.unique(labels)))
        model.mean = values.mean(0)
        model.scale = values.std(0).clip(1)
        x = torch.tensor((values - model.mean) / model.scale, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        for _ in range(250):
            loss = nn.functional.cross_entropy(
                model.net(x + torch.randn_like(x) * 0.04), y
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def classify(self, x):
        return (
            self.net(torch.tensor((x - self.mean) / self.scale, dtype=torch.float32))
            .argmax(-1)
            .numpy()
        )


@dataclass
class Observation:
    points: np.ndarray
    features: np.ndarray
    middle: np.ndarray
    start: int
    offsets: np.ndarray
    contours: np.ndarray

    @property
    def density(self):
        return np.count_nonzero(self.middle) / max(1, self.middle.shape[1])

    @property
    def kind(self):
        return int(np.bincount(self.middle.ravel(), minlength=2)[1:].argmax())


class LandmarkPair:
    join = None
    layout = None
    shape = None
    endpoints = None

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        if not inventory.fixed or inventory.model.count != 2:
            return None
        labels = appearance_modes(train, seed)
        k = len(np.unique(labels))
        if k < 2:
            return None
        self = cls()
        self.inventory = inventory
        self.matrix, self.size = frame(train[0].shape[:2], inventory.centers)
        self.r = round(inventory.radius)
        if self.r < 4:
            return None
        core = np.zeros(512)
        total = np.zeros(512)
        counts = []
        spans = []
        for im in train:
            z, p = self.locate(im)
            if len(p) != 2 or p[1, 0] - p[0, 0] <= 2 * self.r:
                return None
            spans.append(p[1, 0] - p[0, 0])
            total += histogram(z)
            for pt in p:
                core += histogram(window(z, pt, self.r // 2, self.r // 2))
            counts.append(histogram(self.gap(z, p)[0]))
        self.core = (core / core.sum() > 4 * total / total.sum()) & (
            core > 0.001 * core.sum()
        )
        # Learn a local vocabulary without transferring global class IDs.
        counts = np.stack(counts)
        local = feature_modes(np.sqrt(counts), seed)
        if len(np.unique(local)) != k:
            return None
        avg = np.stack([np.mean(counts[local == j], axis=0) for j in range(k)])
        selected = (avg.max(0) > 5) & (avg.max(0) > 0.98 * avg.sum(0))
        self.palette = selected * (avg.argmax(0) + 1)
        if not self.core.any() or not selected.any():
            return None
        obs = [self.observe(*self.locate(im)) for im in train]
        features = np.stack([o.features for o in obs])
        self.net = ViewNet.fit(
            features.reshape(-1, features.shape[-1]), np.repeat(labels, 2), seed
        )
        rows = np.column_stack((self.net.classify(features), [o.kind for o in obs]))
        self.relation = Compatibility.learn(rows, seed)
        if self.relation is None or len(self.relation.tables) != 6:
            return None
        self.heights = np.array(
            [np.median(features[labels == j, :, 0]) for j in range(k)]
        )
        self.gap_limit = np.median(spans) - max(5 * np.std(spans), self.r)
        if self.gap_limit <= 2 * self.r:
            return None
        check = []
        for im in validation:
            z, p = self.locate(im)
            if len(p) != 2 or p[1, 0] - p[0, 0] < self.gap_limit:
                return None
            check.append(self.observe(z, p))
        correct = [
            self.relation.accepts([*self.net.classify(o.features), o.kind])
            and o.density > 0
            for o in check
        ]
        self.agreement = float(np.mean(correct))
        if self.agreement < 0.95 or len({o.kind for o in check}) != k:
            return None
        all_obs = obs + check
        densities = np.array([o.density for o in all_obs])
        self.density = np.median(densities)
        if (
            densities.min() < 0.65 * self.density
            or densities.max() > 1.4 * self.density
        ):
            return None
        offsets = np.stack([o.offsets for o in all_obs])
        if not np.isfinite(offsets).all():
            return None
        delta = offsets[:, 0] - offsets[:, 1]
        # Learn systematic changes in the relative attachment offset caused
        # by each end's pose. Withhold validation images from the regression.
        x = np.stack([o.contours for o in all_obs])
        self.origin = x[: len(obs)].mean(0)
        self.bias = delta[: len(obs)].mean()
        centered = x[: len(obs)] - self.origin
        self.weights = np.linalg.solve(
            centered.T @ centered + np.eye(x.shape[1]),
            centered.T @ (delta[: len(obs)] - self.bias),
        )
        residual = delta - self.bias - (x - self.origin) @ self.weights
        if np.mean(residual[len(obs) :] ** 2) >= np.mean(
            (delta[len(obs) :] - self.bias) ** 2
        ):
            self.weights.fill(0)
            residual = delta - self.bias
        self.limit = np.max(abs(residual))
        self.continuity = ContinuityNet.fit(obs, check, self.density, seed)
        self.shape = ShapeSupport.learn((self.align(im) for im in train), obs, seed)
        if self.shape is not None:
            self.shape.calibrate((self.align(im) for im in validation), check)
        from .endpoint_surface import EndpointSurface

        self.endpoints = EndpointSurface.learn(
            train, validation, labels, inventory, seed
        )
        if self.endpoints is not None:
            self.endpoints.calibrate_pose(
                validation, self.palette, max(1, round(self.r / 3))
            )
            if self.matrix is None and not self.endpoints.vertical:
                from .attachment_layout import AttachmentLayout

                self.layout = AttachmentLayout.learn(
                    self.endpoints, train, validation, labels, self.heights, seed
                )
        return self

    def align(self, im):
        return im if self.matrix is None else cv.warpAffine(im, self.matrix, self.size)

    def locate(self, im):
        p, s = self.inventory.model.locate(im)
        p = p[s >= self.inventory.threshold]
        if self.matrix is not None:
            im = self.align(im)
            p = p @ self.matrix[:, :2].T + self.matrix[:, 2]
        return bins(im), ordered(p)

    def gap(self, z, p):
        a, b = np.rint([p[0, 0] + self.r, p[1, 0] - self.r]).astype(int)
        return z[:, a:b], a

    def describe(self, z, pt):
        r = self.r
        x, y = np.rint(pt).astype(int)
        patch = window(z, pt, r, 2 * r)
        yy, _ = np.where(self.core[patch])
        if not len(yy):
            return pt, [0.0, 0.0]
        low, high = np.percentile(yy, [2, 98])
        return [x, max(0, y - 2 * r) + (low + high) / 2], [high - low, len(yy)]

    def observe(self, z, p):
        patch, a = self.gap(z, p)
        m = self.palette[patch]
        points, features = map(np.asarray, zip(*(self.describe(z, pt) for pt in p)))
        w = max(1, self.r // 3)
        offsets = []
        for pt, side in zip(points, (m[:, :w], m[:, -w:]), strict=True):
            yy = np.nonzero(side)[0]
            offsets.append(np.median(yy) - pt[1] if len(yy) else np.nan)
        contours = []
        step = max(1, round(self.r / 7))
        for i, pt in enumerate(points):
            # Use a fixed-width window even for damaged or cropped objects.
            x, y = np.rint(pt).astype(int)
            u = np.arange(x - self.r, x + self.r).clip(0, z.shape[1] - 1)
            v = np.arange(y - 2 * self.r, y + 2 * self.r).clip(0, z.shape[0] - 1)
            support = self.core[z[np.ix_(v, u)]]
            if i:
                support = support[:, ::-1]
            for j in range(0, support.shape[1] - step + 1, step):
                rows = np.nonzero(support[:, j : j + step])[0]
                contours.append(
                    np.percentile(rows, [2, 98]).mean() - 2 * self.r
                    if len(rows) > 3 * step
                    else 0
                )
        return Observation(
            points, features, m, a, np.array(offsets), np.asarray(contours)
        )

    def attachment_conflict(self, image):
        """Check discrete assignments even when continuous offsets look plausible."""
        from .endpoint_surface import attachment_offsets

        if (
            self.layout is None
            or self.layout.path is None
            or self.endpoints is None
            or self.matrix is not None
            or self.endpoints.vertical
        ):
            return None
        boxes = self.endpoints.boxes(image)
        z, points = self.locate(image)
        if len(points) != 2 or points[1, 0] - points[0, 0] < self.gap_limit:
            return None
        offsets = attachment_offsets(boxes, self.palette[z] > 0, self.endpoints.width)
        if offsets is None:
            return None
        kinds = self.net.classify(self.observe(z, points).features)
        mask = np.zeros(z.shape, "uint8")
        if self.layout.path.mark(mask, self.layout, boxes, kinds, offsets) and mask.any():
            return mask.astype(bool)
        return None

    def predict(self, im):
        pose = None
        boxes = None
        if self.endpoints is not None:
            boxes = self.endpoints.boxes(im)
            result = self.endpoints.predict(im, boxes)
            if result is None and self.endpoints.pose_limit is not None:
                result = self.endpoints.extra(im, boxes)
                difference = self.endpoints.offset(im, boxes)
                if difference is not None:
                    pose = bool(difference > self.endpoints.pose_limit)
            if result is not None:
                return result
        z, p = self.locate(im)
        mask = np.zeros(z.shape, "uint8")
        event = self.score(z, p, mask, self.align(im), pose=pose, boxes=boxes)
        if event is None and pose is False:
            return np.zeros(im.shape[:2], bool), None
        if event is None:
            return None
        if self.matrix is not None:
            mask = cv.warpAffine(
                mask,
                cv.invertAffineTransform(self.matrix),
                im.shape[1::-1],
                flags=cv.INTER_NEAREST,
            )
        return mask > 0, event

    def score(self, z, p, mask, image=None, *, pose=None, boxes=None):
        if not len(p):
            mask.fill(1)
            return "absent_layout"
        if len(p) != 2:
            return None
        if p[1, 0] - p[0, 0] < self.gap_limit:
            mask.fill(1)
            return "contracted_layout"
        item = self.observe(z, p)
        kinds = self.net.classify(item.features)
        a = item.start
        b = a + item.middle.shape[1]

        def envelope(heights, missing=False):
            if (
                self.layout is not None
                and self.layout.path is not None
                and boxes is not None
            ):
                from .endpoint_surface import attachment_offsets

                offsets = (
                    None
                    if missing
                    else attachment_offsets(
                        boxes, self.palette[z] > 0, self.endpoints.width
                    )
                )
                if (missing or offsets is not None) and self.layout.path.mark(
                    mask, self.layout, boxes, kinds, offsets
                ):
                    return
            lo = item.points[:, 1] - heights / 2
            hi = item.points[:, 1] + heights / 2
            cv.fillConvexPoly(
                mask, np.int32([[a, lo[0]], [b, lo[1]], [b, hi[1]], [a, hi[0]]]), 1
            )

        if item.density < self.density * 0.35:
            if self.shape is not None and image is not None:
                occupied = self.shape.present(image[:, a:b])
                if occupied is not None:
                    mask[:, a:b] = occupied
                    return "unfamiliar_middle"
            envelope(self.heights[kinds], missing=True)
            return "missing_middle"
        if item.density > self.density * 1.5:
            mask[:, a:b] = cv.dilate(
                np.uint8(item.middle > 0), np.ones((3, 3), "uint8")
            )
            return "surplus_middle"
        row = [*kinds, item.kind]
        if not self.relation.accepts(row):
            mask[:, a:b] = item.middle > 0
            if self.layout is not None and boxes is not None:
                from .endpoint_surface import attachment_offsets

                offsets = attachment_offsets(
                    boxes, self.palette[z] > 0, self.endpoints.width
                )
                targets = [
                    self.relation.expected(row, i) - {kind}
                    for i, kind in enumerate(kinds)
                ]
                if self.layout.mark(mask, boxes, offsets, kinds, targets):
                    return "variant_disagreement"
            for i, (point, kind) in enumerate(zip(item.points, kinds, strict=True)):
                x, y = point
                for target in self.relation.expected(row, i):
                    if target == kind:
                        continue
                    for sign in (-1, 1):
                        ends = y + sign * self.heights[[kind, target]] / 2
                        cv.rectangle(
                            mask,
                            (round(x - self.r), round(ends.min())),
                            (round(x + self.r), round(ends.max())),
                            1,
                            -1,
                        )
            return "variant_disagreement"
        if self.continuity is not None:
            damaged = self.continuity.detect(item.middle)
            if damaged is not None:
                mask[:, a:b] = damaged
                return "interruption"
        if self.join is not None:
            changed = self.join.detect(item.middle)
            if changed is not None:
                mask[:, a:b] = changed
                return "join"
        expected = self.bias + (item.contours - self.origin) @ self.weights
        if pose is None:
            pose = abs(item.offsets[0] - item.offsets[1] - expected) > self.limit
        if pose:
            envelope(self.heights[kinds])
            return "relative_position"
        return None
