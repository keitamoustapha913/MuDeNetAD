"""Learn relative motion between a recurring interior and its surrounding frame."""

import cv2 as cv
import numpy as np

from .atlas import detail, locate, pad_mask, patch, salient
from .context import ContextNet


def interior(mask):
    """The varying region must be contained in the discovered component."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    x, y, w, h, area = stats.T
    valid = (x > 0) & (y > 0) & (x + w < mask.shape[1]) & (y + h < mask.shape[0])
    valid[0] = False  # Background may itself be enclosed by varying borders.
    if not valid.any():
        return None
    return labels == (area * valid).argmax()


def stable_frame(variation, active):
    """Estimate the frame surrounding the moving interior from normal variants."""
    stable = np.uint8(~variation)
    stable = cv.morphologyEx(stable, cv.MORPH_OPEN, np.ones((5, 5), "uint8"))
    count, _, stats, _ = cv.connectedComponentsWithStats(stable)
    if count < 2:
        return None
    x, y, w, h, area = stats[1 + stats[1:, -1].argmax()]
    if area < 0.5 * w * h or active[y : y + h, x : x + w].sum() != active.sum():
        return None
    return np.array([x + w / 2, y + h / 2]) - np.array(stable.shape[::-1]) // 2, (
        float(w),
        float(h),
    )


def rotated_frame(frame, center, angle, expected):
    """Rotate the frame offset around the matched kernel's local origin."""
    offset, dimensions = frame
    rotation = cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
    position = tuple(center + rotation @ offset)
    polygon = cv.boxPoints((position, dimensions, float(-angle)))
    result = np.zeros(expected.shape, "uint8")
    cv.fillConvexPoly(result, np.int32(np.rint(polygon)), 1)
    if angle % 90:
        # An oblique placement violates both the learned axis-aligned slot
        # and the support of the observed rotated frame.
        result[expected] = 1
    return result > 0


class RelativeMotion:
    ranker = None

    @classmethod
    def learn(cls, images, atlas, labels, seed):
        obj = cls()
        obj.half = np.minimum(
            np.asarray(atlas.box[2:]) // 2,
            np.minimum(
                atlas.poses.min(0), np.array(images.shape[2:0:-1]) - atlas.poses.max(0)
            ),
        )
        crops = np.stack([patch(im, p, obj.half) for im, p in zip(images, atlas.poses)])
        means = np.stack(
            [crops[labels == k].mean(0, dtype="f") for k in np.unique(labels)]
        )
        variation = salient(means.std(0).mean(2))
        active = interior(variation)
        if active is None:
            return None
        obj.footprint = stable_frame(variation, active)
        obj.region = pad_mask(active, round(np.sqrt(active.sum()) / 5))
        obj.frame = detail(means.mean(0))
        obj.frame[obj.region] = 0
        if not obj.frame.any():
            return None
        obj.masks = []
        obj.references = []
        for mean in means:
            edges = detail(mean) * obj.region
            if not edges.any():
                return None
            obj.references.append(edges[obj.region])
            mask = np.uint8(pad_mask(salient(edges), 1))
            contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
            cv.drawContours(mask, contours, -1, 1, -1)
            obj.masks.append(mask.astype(bool))
        obj.anchor = atlas.anchor
        obj.radius = int(atlas.displacement.max() * 2)
        obj.scale = atlas.poses.std(0).clip(1)
        pairs = []
        quality = []
        for image, p, k in zip(images, atlas.poses, labels):
            q, confidence = obj.match(image, p, k)
            pairs.append([p, q])
            quality.append(confidence)
        obj.floor = np.min(quality, axis=0)
        pairs = np.asarray(pairs)
        obj.low = pairs[:, 1].min(0)
        obj.high = pairs[:, 1].max(0)
        obj.net = ContextNet.fit((pairs - obj.anchor) / obj.scale, seed)
        if not obj.net.selected.any():
            return None
        # Calibrate with the uncertainty of the two integer peak locations.
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        offsets = np.stack([corners, -corners], axis=1)
        probes = pairs[:, None] + offsets
        normalized = (probes.reshape(-1, 2, 2) - obj.anchor) / obj.scale
        obj.limit = max(1.0, float(obj.net.deviations(normalized).max()))
        return obj

    def match(self, image, p, k):
        field = detail(image)
        score, q = locate(field, self.frame, self.anchor, self.radius)
        inner = patch(field, p, self.half)
        if inner.shape != self.frame.shape:
            return q, (-1, -1)
        observed, reference = inner[self.region], self.references[k]
        scale = np.linalg.norm(observed) * np.linalg.norm(reference)
        similarity = float(observed @ reference / max(scale, 1e-8))
        return q, (score, similarity)

    def evaluate(self, image, p, k):
        q, confidence = self.match(image, p, k)
        # An abnormal outer position needs the whole-component check.
        if np.any(q < self.low) or np.any(q > self.high):
            return 0.0, q
        if np.any(np.asarray(confidence) + np.finfo(np.float32).eps < self.floor):
            return 0.0, q
        pair = (np.array([[p, q]]) - self.anchor) / self.scale
        return float(self.net.deviations(pair).max()), q

    def calibrate(self, validation, atlas):
        for image in validation:
            codes, p = atlas.match(detail(image))
            value, _ = self.evaluate(image, p, codes.argmax())
            self.limit = max(self.limit, value)

    def predict(self, image, p, k, *, whole_candidate=False):
        value, q = self.evaluate(image, p, k)
        if value <= self.limit:
            return None
        if whole_candidate and self.ranker is not None:
            detail_score, frame_score = self.ranker.scores(image, (p,q), self)
            if detail_score > frame_score:
                # The surrounding frame supports the detail's position.
                # Let the whole-component detector localize the displacement.
                return None
        # Both the observed detail and the position predicted by its frame
        # are implicated. A detail outside the frame is a separate case.
        mask = self.masks[k]
        y, x = np.where(mask)
        delta = np.asarray(p) - q
        if (np.abs(np.stack([x, y], 1) - self.half + delta) >= self.half).any():
            return None
        result = np.zeros(image.shape[:2], dtype=bool)
        for center in (p, q):
            patch(result, center, self.half)[mask] = True
        return result
