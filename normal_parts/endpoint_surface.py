"""Learn endpoint silhouettes and the appearance of repeated internal parts."""

import itertools
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.signal import find_peaks
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .linked import rectangle, supports


def thumbnail(image):
    return cv.resize(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv.INTER_AREA,
    )


def sample(image, level, radius):
    boxes = supports(image, level, radius)
    if len(boxes) != 2:
        return None
    mask = np.zeros(image.shape[:2], "f")
    for box in boxes:
        rectangle(mask, box, 1)
    gray = thumbnail(image)
    target = cv.resize(mask, gray.shape[::-1], interpolation=cv.INTER_AREA)
    return np.stack([gray, target * 255], 2).astype("uint8")


def fit(train, seed, level, radius, steps=520):
    """Distill candidate regions into a grayscale segmenter with brightness jitter."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = [m for im in train if (m := sample(im, level, radius)) is not None]
    if len(rows) < 0.95 * len(train) or min(rows[0].shape[:2]) <= 64:
        return None
    data = np.stack(rows)
    net = SurfaceNet(1).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0008
        idx = rng.integers(
            [len(data), data.shape[1] - 64, data.shape[2] - 64], size=(24, 3)
        )
        batch = torch.from_numpy(
            np.stack([data[j, y : y + 64, x : x + 64] for j, y, x in idx])
        ).float()
        image = batch[:, :, :, :1] * torch.empty(24, 1, 1, 1).uniform_(0.7, 1.3)
        out = net(image)
        loss = F.binary_cross_entropy_with_logits(
            out, F.avg_pool2d(batch[:, :, :, 1] / 255, 2)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def detect(net, im, minimum):
    logits = net.raw(thumbnail(im)[:, :, None])
    mask = cv.resize(logits, im.shape[1::-1]) > 0
    out = []
    for contour in cv.findContours(
        np.uint8(mask), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
    )[0]:
        if cv.contourArea(contour) < minimum:
            continue
        (x, y), (w, h), ang = cv.minAreaRect(contour)
        if abs(ang) > 45:
            w, h, ang = h, w, ang - np.sign(ang) * 90
        out.append([x, y, w, h, ang])
    return np.asarray(sorted(out)).reshape(-1, 5)


def transform(box, side, points):
    """Mirror the second endpoint so the interior always faces the same way."""
    x, y, w, h, ang = box
    coords = (points - 0.5) * [w * (1 - 2 * side), h]
    return np.float32(coords @ cv.getRotationMatrix2D((0, 0), ang, 1)[:, :2] + [x, y])


def patch(im, box, side):
    v, u = np.mgrid[0:1:96j, 0:1:96j]
    grid = transform(box, side, np.stack([u, v], 2))
    return cv.remap(im, grid, None, cv.INTER_LINEAR)


@dataclass
class Pattern:
    color: np.ndarray
    regions: list
    columns: np.ndarray
    peak: float

    @classmethod
    def learn(cls, patches):
        """Find consistent interior subdivisions in the mean aligned color profile."""
        if len(patches) < 8:
            return None
        mean = np.mean(patches, axis=0)
        chroma = mean.max(2) - mean.min(2)
        saturated = chroma >= np.quantile(chroma, 0.88)
        if not saturated.any():
            return None
        color = mean[saturated].mean(0)
        color -= color.mean()
        norm = np.linalg.norm(color)
        if norm < 1:
            return None
        color /= norm
        response = mean @ color
        columns = (response > 0.8 * response.max()).mean(0)
        active = columns > 0.65 * columns.max()
        if not active.any():
            return None
        rows = response[:, active].mean(1)
        y = np.flatnonzero(rows > 0.55 * rows.max())
        if not len(y):
            return None
        cuts = find_peaks(-rows, prominence=0.13 * rows.max())[0]
        cuts = cuts[(cuts > y.min()) & (cuts < y.max())]
        edges = np.r_[y.min(), cuts, y.max() + 1]
        x = np.flatnonzero(response[y].mean(0) > 0.27 * response.max())
        if not len(x) or np.min(np.diff(edges)) <= 4:
            return None
        regions = [(x.min(), a, x.max() + 1, b) for a, b in itertools.pairwise(edges)]
        return cls(color, regions, active, rows.max())

    def strength(self, view):
        response = view @ self.color
        return np.array(
            [
                response[a + 2 : b - 2, self.columns].mean() / self.peak
                for _, a, _, b in self.regions
            ]
        )

    def continuity(self, view):
        """Measure the weakest short span between neighboring section centers."""
        profile = (view @ self.color)[:, self.columns].mean(1) / self.peak
        centers = [(a + b) // 2 for _, a, _, b in self.regions]
        return min(
            (
                np.convolve(profile[a:b], np.ones(5) / 5, mode="valid").min()
                for a, b in itertools.pairwise(centers)
                if b - a >= 5
            ),
            default=1.0,
        )

    def mark(self, mask, box, side, missing):
        if missing.all():
            rectangle(mask, box * [1, 1, 0.95, 0.94, 1], 1)
            return "endpoint_appearance"
        for (u, a, v, b), lost in zip(self.regions, missing, strict=True):
            if lost:
                points = np.float32([[u, a], [u, b], [v, b], [v, a]]) / 96
                polygon = transform(box, side, points)
                cv.fillConvexPoly(mask, np.rint(polygon).astype("i"), 1)
        return "endpoint_part"


def local_offset(box, side, membership, width):
    """Measure a connection in the oriented frame of one visible component."""
    x, y, w, _, angle = box
    start = round(x + w / 2) if side == 0 else round(x - w / 2) - width
    if start < 0 or start + width > membership.shape[1]:
        return None
    yy, xx = np.where(membership[:, start : start + width])
    if len(yy) < width:
        return None
    theta = np.radians(angle)
    return np.median((yy - y) * np.cos(theta) - (xx + start - x) * np.sin(theta))


def attachment_offsets(boxes, membership, width):
    """Measure attachment heights in each component's own coordinate frame."""
    if len(boxes) != 2:
        return None
    offsets = [local_offset(b, i, membership, width) for i, b in enumerate(boxes)]
    return None if None in offsets else np.asarray(offsets)


def attachment_difference(boxes, membership, width):
    offsets = attachment_offsets(boxes, membership, width)
    if offsets is not None:
        return abs(offsets[0] - offsets[1])
    return None


class EndpointSurface:
    pose_limit = None
    gap_limit = None

    def calibrate_pose(self, validation, palette, width):
        self.width = width
        self.palette = palette
        differences = []
        for im in validation:
            boxes = self.boxes(im)
            value = self.offset(im, boxes)
            if value is not None:
                differences.append(value)
        if len(differences) >= 0.95 * len(validation):
            self.pose_limit = max(differences) + width / 4

    def offset(self, image, boxes):
        from .landmark_pair import bins

        im = np.rot90(image) if self.vertical else image
        return attachment_difference(boxes, self.palette[bins(im)] > 0, self.width)

    def boxes(self, image):
        im = np.rot90(image) if self.vertical else image
        return detect(self.net, im, self.minimum)

    def extra(self, image, boxes):
        if len(boxes) != 3:
            return None
        im = np.rot90(image) if self.vertical else image
        mask = np.zeros(im.shape[:2], "uint8")
        rectangle(mask, boxes[1] * [1, 1, 0.92, 0.92, 1], 1)
        if self.vertical:
            mask = np.rot90(mask, -1)
        return mask > 0, "extra_support"

    @classmethod
    def learn(cls, train, validation, labels, inventory, seed):
        self = cls()
        dx, dy = np.abs(np.diff(inventory.centers, axis=0)[0])
        self.vertical = dy > dx
        if self.vertical:
            train = np.rot90(train, axes=(1, 2))
        gray = np.stack([thumbnail(im) for im in train[::10]])
        level = round(2 * np.percentile(gray, 20))
        radius = max(1, round(0.3 * inventory.radius))
        self.minimum = 1.5 * radius**2
        self.net = fit(train, seed, level, radius)
        if self.net is None:
            return None
        groups = []
        for kind in np.unique(labels):
            samples = []
            for j in np.flatnonzero(labels == kind)[::3]:
                boxes = detect(self.net, train[j], self.minimum)
                if len(boxes) == 2:
                    samples.extend(
                        (b[3], patch(train[j], b, i)) for i, b in enumerate(boxes)
                    )
            pattern = Pattern.learn([p for h, p in samples])
            if pattern is None:
                return None
            groups.append((np.median([h for h, p in samples]), pattern))
        self.heights, self.patterns = map(np.asarray, zip(*groups))
        scores = []
        continuity = []
        widths = []
        for im in validation:
            rows = self.observe(im)
            if not rows:
                return None
            scores.extend(s.min() for _, _, s in rows)
            view = np.rot90(im) if self.vertical else im
            for i, (box, pattern, _) in enumerate(rows):
                continuity.append(pattern.continuity(patch(view, box, i)))
                widths.append(box[2])
        if min(scores) < 0.6:
            return None
        self.limit = 0.7 * min(scores)
        self.gap_limit = 0.7 * min(continuity)
        self.typical_width = np.median(widths)
        self.max_width = max(widths) + np.std(widths)
        return self

    def observe(self, image, boxes=None):
        im = np.rot90(image) if self.vertical else image
        if boxes is None:
            boxes = self.boxes(image)
        if len(boxes) != 2:
            return []
        rows = []
        for i, b in enumerate(boxes):
            pattern = self.patterns[np.argmin(abs(self.heights - b[3]))]
            rows.append((b, pattern, pattern.strength(patch(im, b, i))))
        return rows

    def predict(self, image, boxes=None):
        for i, (box, pattern, scores) in enumerate(self.observe(image, boxes)):
            missing = scores < self.limit
            split = False
            if self.gap_limit is not None:
                view = np.rot90(image) if self.vertical else image
                if box[2] > self.max_width:
                    # An adjacent object can enlarge the segmented region. Recheck
                    # the expected footprint anchored at its outer edge.
                    box = box.copy()
                    shift = (2 * i - 1) * (box[2] - self.typical_width) / 2
                    angle = np.radians(box[4])
                    box[:2] += shift * np.array([np.cos(angle), np.sin(angle)])
                    box[2] = self.typical_width
                    scores = pattern.strength(patch(view, box, i))
                    missing = scores < self.limit
                split = (
                    not missing.any()
                    and pattern.continuity(patch(view, box, i)) < self.gap_limit
                )
                if split:
                    missing[:] = True
            if missing.any():
                shape = image.shape[:2]
                mask = np.zeros(shape[::-1] if self.vertical else shape, "uint8")
                event = pattern.mark(mask, box, i, missing)
                if self.vertical:
                    mask = np.rot90(mask, -1)
                return mask > 0, "split_endpoint" if split else event
        return None
