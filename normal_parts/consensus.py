"""Discover repeatable subregions and align observations to their normal appearance."""

import itertools

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .palette import lookup_labels


def frame(box, sign, radius):
    angle = np.deg2rad(box[4])
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]])
    axes = np.stack([sign * u, v], axis=1)
    return np.float32(np.column_stack([axes, box[:2] - axes @ np.full(2, radius)]))


def crop(image, matrix, radius):
    side = 2 * radius + 1
    return cv.warpAffine(
        image, matrix, (side, side), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    )


class Consensus:
    """A stable interior seeds each part. Less certain pixels estimate its extent."""

    @classmethod
    def learn(cls, masks):
        obj = cls()
        obj.frequency = np.float32(masks.mean(0))
        _, labels, stats, centers = cv.connectedComponentsWithStats(
            np.uint8(obj.frequency >= 0.99)
        )
        areas = stats[1:, 4]
        if not len(areas):
            return None
        keep = np.flatnonzero(areas >= 0.1 * areas.max()) + 1
        # A common cross-section permits a one-dimensional gap measurement.
        # Otherwise assign the material to its nearest stable center in 2D.
        cores = [labels == i for i in keep]
        obj.transpose = np.ptp(centers[keep, 0]) > np.ptp(centers[keep, 1])
        oriented = [core.T if obj.transpose else core for core in cores]
        obj.columns = np.logical_and.reduce([c.any(0) for c in oriented])
        axis = 0 if obj.transpose else 1
        keep = keep[np.argsort(centers[keep, axis])]
        obj.cores = [labels == i for i in keep]
        y = centers[keep, axis]
        obj.span = slice(round(y[0]), round(y[-1]))
        obj.gap_limit = max(obj.gap(mask) for mask in masks)
        obj.regions = []
        foreground = obj.frequency > 0.5
        if obj.columns.any():
            if obj.transpose:
                foreground = foreground.T
            cuts = np.r_[
                0, np.rint((y[1:] + y[:-1]) / 2).astype(int), foreground.shape[0]
            ]
            for start, end in itertools.pairwise(cuts):
                x, v, w, h = cv.boundingRect(np.uint8(foreground[start:end]))
                region = (start + v, x, h, w) if obj.transpose else (x, start + v, w, h)
                obj.regions.append(region)
        else:
            rows, cols = np.where(foreground)
            assignment = cKDTree(centers[keep]).query(np.stack([cols, rows], 1))[1]
            for i in range(len(keep)):
                select = assignment == i
                points = np.int32(np.stack([cols[select], rows[select]], 1))
                obj.regions.append(cv.boundingRect(points))
        return obj

    def gap(self, mask):
        if not self.columns.any() or self.span.stop <= self.span.start:
            return 0
        if self.transpose:
            mask = mask.T
        present = mask[self.span, self.columns].mean(1) > 0.5
        return np.diff(np.r_[-1, np.flatnonzero(present), len(present)]).max() - 1

    def shift(self, mask):
        margin = max(1, len(mask) // 10)
        ref = self.frequency[margin:-margin, margin:-margin]
        corr = cv.matchTemplate(np.float32(mask), ref, cv.TM_CCORR_NORMED)
        _, quality, _, location = cv.minMaxLoc(corr)
        return np.array(location) - margin if quality > 0.8 else np.zeros(2, dtype=int)


class AlignedParts:
    @classmethod
    def learn(cls, images, boxes, heights, width, membership):
        obj = cls()
        obj.heights = heights
        obj.radius = round(width)
        obj.min_width = boxes[:, :, 2].min()
        obj.membership = membership
        obj.models = []
        obj.limit = 0.0
        samples = [[] for _ in heights]
        for im, pair in zip(images, boxes):
            for box, sign in zip(pair, (1, -1)):
                matrix = frame(box, sign, obj.radius)
                samples[obj.index(box)].append(crop(im, matrix, obj.radius))
        for height, parts in zip(heights, samples):
            masks = np.stack([lookup_labels(im, membership) for im in parts])
            model = Consensus.learn(masks)
            if model is None:
                return None
            patches = np.stack(
                [obj.smooth(im, model.shift(mask)) for im, mask in zip(parts, masks)]
            )
            model.mean = patches.mean(0).astype("f")
            model.std = patches.std(0).astype("f").clip(10)
            y, x = np.mgrid[-obj.radius : obj.radius + 1, -obj.radius : obj.radius + 1]
            model.interior = (abs(x) < width / 2) & (abs(y) < height / 2)
            obj.models.append(model)
        return obj

    @staticmethod
    def smooth(im, shift):
        x, y = shift
        moved = cv.warpAffine(im, np.float32([[1, 0, -x], [0, 1, -y]]), im.shape[1::-1])
        return cv.GaussianBlur(moved, (7, 7), 1.5)

    def index(self, box):
        return np.argmin(abs(self.heights - box[3]))

    def observe(self, image, boxes):
        """Align both patches, correcting clipped proposals in boxes in place."""
        for box, sign in zip(boxes, (1, -1)):
            model = self.models[self.index(box)]
            matrix = frame(box, sign, self.radius)
            patch = crop(image, matrix, self.radius)
            mask = lookup_labels(patch, self.membership)
            shift = model.shift(mask)
            matrix[:, 2] += matrix[:, :2] @ shift
            if box[2] < self.min_width:
                # A clipped detection shifts the estimated center and can leave
                # normal material outside the inferred footprint.
                box[:2] += matrix[:, :2] @ shift
                box[2] = self.radius
            moved = self.smooth(patch, shift)
            delta = (moved.astype("f") - model.mean) / model.std
            error = cv.blur(np.sqrt(np.mean(delta**2, axis=2)), (9, 9)) * model.interior
            yield (
                model,
                lookup_labels(crop(image, matrix, self.radius), self.membership),
                matrix,
                error,
            )

    def calibrate(self, pairs):
        for image, boxes in pairs:
            for model, mask, _, error in self.observe(image, boxes.copy()):
                model.gap_limit = max(model.gap_limit, model.gap(mask))
                self.limit = max(self.limit, float(error.max()))

    def damage(self, observations, score):
        for _, _, matrix, error in observations:
            if error.max() <= self.limit:
                continue
            _, labels = cv.connectedComponents(np.uint8(error > self.limit / 2))
            support = np.isin(labels, np.unique(labels[error > self.limit]))
            score[
                cv.warpAffine(
                    np.uint8(support), matrix, score.shape[::-1], flags=cv.INTER_NEAREST
                )
                > 0
            ] = 0.95
        return bool(score.any())
