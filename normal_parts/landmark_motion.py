"""Discover component support by testing which pixels follow a neural landmark."""

import cv2 as cv
import numpy as np

from .atlas import Atlas, detail
from .data import register, translate
from .detector import Detector
from .discovery import appearance_modes
from .landmark_targets import correspondence
from .relative import interior


def within_mode(images, labels):
    return np.mean(
        [images[labels == k].std(0, dtype="f").mean(2) for k in np.unique(labels)],
        axis=0,
    )


def motion_box(images, labels, points, baseline, radius):
    center = np.median(points, axis=0)
    fixed = np.stack(
        [
            translate(image, np.rint(center - point))
            for image, point in zip(images, points, strict=True)
        ]
    )
    gain = baseline - within_mode(fixed, labels)
    gain = cv.GaussianBlur(gain, (0, 0), max(1, radius / 12))
    peak = gain.max()
    if peak <= 0:
        return None
    size = 2 * round(radius / 8) + 1
    mask = cv.morphologyEx(
        np.uint8(gain > peak * 0.15), cv.MORPH_CLOSE, np.ones((size, size), "uint8")
    )
    stats = cv.connectedComponentsWithStats(mask)[2][1:]
    for x, y, w, h, area in sorted(stats, key=lambda row: -row[-1]):
        if not (x <= center[0] < x + w and y <= center[1] < y + h):
            continue
        if min(w, h) < 12 or area < 0.4 * w * h:
            continue
        region = np.s_[y : y + h, x : x + w]
        if gain[region].mean() < 0.1 * baseline[region].mean():
            continue
        return tuple(map(int, (x, y, w, h)))
    return None


def learn_variant_detector(inventory, train, seed, *, rank_frames=False):
    if not inventory.fixed or len(np.unique(appearance_modes(train, seed))) < 2:
        return None
    aligned, template, shifts = register(train)
    centers = np.rint(inventory.centers).astype(int)
    if np.any(template[centers[:, 1], centers[:, 0]] < 0.5):
        return None
    labels = appearance_modes(aligned, seed)
    if len(np.unique(labels)) < 2:
        return None
    model = inventory.model
    points = correspondence(
        np.stack([model.locate(im)[0][: model.count] for im in train])
    )
    points += shifts[:, None]
    baseline = within_mode(aligned, labels)
    boxes = [
        motion_box(aligned, labels, slot, baseline, inventory.radius)
        for slot in points.transpose(1, 0, 2)
    ]
    if None in boxes or len(set(boxes)) != len(boxes):
        return None
    features = np.stack([detail(im) for im in aligned])
    candidates = [Atlas(features, labels, box) for box in sorted(boxes)]
    del features
    if any(np.any(a.displacement >= np.array(a.box[2:]) * 0.5) for a in candidates):
        return None
    detector = Detector.from_regions(aligned, labels, template, candidates, seed)
    detector.resolve_variant = True
    for i, atlas in enumerate(detector.atlases, 1):
        if i in detector.relative:
            # A varying strip that touches the crop edge may belong to the
            # surrounding product. Prefer the interior tracked by the frame.
            atlas.interior = interior(atlas.support)
            atlas.footprint = detector.relative[i].footprint
            if rank_frames:
                from .frame_rank import FrameRank

                motion = detector.relative[i]
                motion.ranker = FrameRank.learn(aligned, atlas.poses, motion, seed)
    return detector
