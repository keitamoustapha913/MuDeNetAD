"""Look for an intact end before inferring the location of an absent landmark."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .free_end import views
from .orphan_body import project


def descriptors(patches):
    tiles = np.float32(patches)
    detail = np.stack([cv.Sobel(p, cv.CV_32F, 1, 0) for p in tiles])
    combined = []
    for field in (tiles, detail):
        z = field - field.mean((1, 2), keepdims=True)
        combined.append(z / np.maximum(1, z.std((1, 2), keepdims=True)))
    return np.stack(combined, axis=1)


def similarities(reference, patches):
    # Search for a terminal match even if segmentation misplaced the endpoint.
    windows = np.lib.stride_tricks.sliding_window_view(
        descriptors(patches), (24, 24), axis=(2, 3)
    )[:, :, 8:17:2, 8:33:2]
    queries = windows.transpose(0, 2, 3, 1, 4, 5).reshape(-1, 2 * 24 * 24)
    queries = queries / np.maximum(1, np.linalg.norm(queries, axis=1, keepdims=True))
    scores = (queries @ reference.T).reshape(len(patches), -1, len(reference)).max(1)
    return np.mean(np.sort(scores, axis=1)[:, -5:], axis=1)


@dataclass
class TipMemory:
    reference: np.ndarray
    radius: float
    offset: float
    limits: dict
    poses: np.ndarray | None = None

    @classmethod
    def learn(cls, train, rows, body):
        examples = []
        offsets = []
        poses = []
        radius = body.body.radius
        for image, row in zip(train, rows, strict=True):
            for j, anchor in enumerate(row[:-1, :2]):
                area, ends = body.measure(image, np.delete(row[:-1, :2], j, axis=0))
                if area <= body.low or ends is None:
                    continue
                near, far = np.argsort(np.linalg.norm(ends - anchor, axis=1))
                if (
                    np.linalg.norm(ends[near] - anchor) > 2 * radius
                    or np.linalg.norm(ends[far] - anchor) < 3 * radius
                ):
                    continue
                axis = ends[near] - ends[far]
                axis /= np.linalg.norm(axis)
                poses.append([anchor, ends[far]])
                offsets.append(float((anchor - ends[near]) @ axis))
                examples.append(views(image, ends[[near, far]], radius)[1])
        if len(examples) < 16:
            return None
        ref = descriptors(examples)[:, :, 12:36, 20:44].reshape(len(examples), -1)
        ref /= np.maximum(1, np.linalg.norm(ref, axis=1, keepdims=True))
        offset = float(np.median(offsets))
        return cls(
            ref,
            radius,
            offset,
            {"examples": len(ref), "offset": offset, "radius": radius},
            np.asarray(poses),
        )

    def masks(self, image, ends):
        out = {"both": project(image.shape[:2], ends, self.radius)}
        scores = similarities(self.reference, views(image, ends, self.radius))
        a, b = ends[np.argsort(scores)]
        axis = (a - b) / np.linalg.norm(a - b)
        for key, distance in (("unit", self.radius), ("learned", self.offset)):
            mask = np.zeros(image.shape[:2], np.uint8)
            cv.circle(
                mask,
                tuple(np.rint(a + axis * distance).astype(int)),
                round(self.radius),
                1,
                -1,
            )
            out[key] = mask > 0
            cv.circle(
                mask,
                tuple(np.rint(b - axis * distance).astype(int)),
                round(self.radius),
                1,
                -1,
            )
            out[key + "_pair"] = mask > 0
        if self.poses is not None:
            centers = np.stack((a + axis * self.offset, b - axis * self.offset))
            alternatives = np.stack((centers, np.stack((b, a))), axis=1)
            distances = np.linalg.norm(
                (self.poses[None] - alternatives[:, None]).reshape(2, -1, 4), axis=2
            )
            hull = cv.convexHull(np.float32(self.poses[:, 0]))
            inside = np.array(
                [
                    cv.pointPolygonTest(hull, tuple(map(float, c)), False) >= 0
                    for c in centers
                ]
            )
            for name, index in (
                ("hull", int(not inside[0] and inside[1])),
                ("nearest", int(distances.min(1).argmin())),
                ("neighbors", int(np.sort(distances, axis=1)[:, :5].mean(1).argmin())),
            ):
                out[name] = (
                    out["learned"]
                    if not index
                    else out["learned_pair"] & ~out["learned"]
                )
        return out
