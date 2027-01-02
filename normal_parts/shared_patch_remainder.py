"""Discover recurring sizes and appearances after explaining compact items."""

from collections import Counter

import cv2 as cv
import numpy as np


def residual(images, area, points, k, reference):
    delta = np.abs(images - reference) * area
    for frame, centers in zip(delta, points, strict=True):
        for y, x in centers:
            cv.circle(frame, (int(x), int(y)), k // 2, 0, -1)
    return delta


def instances(frame, cut, k):
    mask = (frame * 255 > cut).astype("B")
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        if cv.contourArea(c) < k:
            continue
        pos, (w, h), angle = cv.minAreaRect(c)
        if w < h:
            w, h = h, w
            angle += 90
        yield round(w), pos, angle


def discover(rows, k):
    """Keep distinct size modes with a repeatable positive quantity."""
    radius = max(1, k // 5)
    freq = Counter(length for row in rows for length, _, _ in row)
    modes = []
    for size, _ in freq.most_common():
        if any(abs(size - s) <= 2 * radius for s, _ in modes):
            continue
        counts = [
            sum(abs(length - size) <= radius for length, _, _ in row) for row in rows
        ]
        number, n = Counter(counts).most_common(1)[0]
        if number and n > len(rows) / 2:
            modes.append((size, number))
    return sorted(modes)


def templates(frames, k, cut):
    rows = [list(instances(frame, cut, k)) for frame in frames]
    modes = discover(rows, k)
    if not modes:
        return [], [], cut
    half = max(s for s, _ in modes) // 2 + k // 2
    shape = (2 * half + 1, k)
    patterns = []
    for size, _ in modes:
        crops = []
        for frame, row in zip(frames, rows, strict=True):
            for length, pos, angle in row:
                if abs(size - length) > max(1, k // 5):
                    continue
                matrix = cv.getRotationMatrix2D(pos, angle, 1)
                matrix[:, 2] += np.array([half, k // 2]) - pos
                patch = cv.warpAffine(frame, matrix, shape)
                crops.append(patch)
        stack = np.stack(crops)
        # Align the ends without assigning any semantic meaning to them.
        asym = stack - stack[:, :, ::-1]
        axis = asym[np.argmax((asym**2).sum((1, 2)))]
        for _ in range(8):
            flip = (asym * axis).sum((1, 2)) < 0
            axis = np.where(flip[:, None, None], -asym, asym).mean(0)
        aligned = np.where(flip[:, None, None], stack[:, :, ::-1], stack)
        patterns.append(np.median(aligned, axis=0))
    return modes, patterns, cut


def proposals(frame, patterns, count):
    h, w = frame.shape
    side = int(np.ceil(np.hypot(w, h)))
    size = patterns[0].shape
    candidates = []
    for angle in range(0, 180, 5):
        transform = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        transform[:, 2] += [(side - w) / 2, (side - h) / 2]
        aligned = cv.warpAffine(frame, transform, (side, side))
        # Normalized squared error downweights weak but correlated background.
        for j, pattern in enumerate(patterns):
            for flip in (False, True):
                match = cv.matchTemplate(
                    aligned, pattern[:, ::-1] if flip else pattern, cv.TM_SQDIFF_NORMED
                )
                score, _, (x, y), _ = cv.minMaxLoc(match)
                if score >= 1:
                    continue
                m = transform.copy()
                m[:, 2] -= [x, y]
                if flip:
                    m[0] *= -1
                    m[0, 2] += size[1] - 1
                candidates.append((1 - score, j, m))
    chosen = []
    used = np.zeros_like(frame, dtype=bool)
    for score, j, m in sorted(candidates, key=lambda r: -r[0]):
        patch = patterns[j]
        mask = (
            cv.warpAffine(patch, m, (w, h), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR)
            > patch.max() * 0.3
        )
        if not mask.any() or (mask & used).sum() > 0.35 * mask.sum():
            continue
        used |= mask
        chosen.append((score, j, m, mask))
        if len(chosen) >= count + 1:
            break
    return chosen


def learn(images, area, points, k):
    reference = np.median(images, axis=0)
    delta = np.abs(images - reference)[:, area > 0]
    cut = cv.threshold((delta * 255).astype("B"), 0, 1, cv.THRESH_OTSU)[0]
    modes, patterns, _ = templates(residual(images, area, points, k, reference), k, cut)
    return modes, patterns, reference, cut


def scan(images, area, points, k, nt):
    modes, patterns, reference, cut = learn(images[:nt], area, points[:nt], k)
    if not modes:
        return None
    frames = residual(images, area, points, k, reference)
    count = sum(n for _, n in modes)
    rows = [proposals(f, patterns, count) for f in frames]
    return modes, patterns, frames, cut, rows


def material(images, area, points, k, nt, held):
    from .shared_mobile_remainder import Remainder, profiles
    from .shared_mobile_templates import Space

    images = (images * 255).round().astype("B")
    space = Space(images[:nt].mean(0).astype("f"), area, 0, k // 2)
    bank = np.stack(
        [
            profiles(im, np.column_stack([xy[:, ::-1], np.ones(len(xy))]), space)
            for im, xy in zip(images, points, strict=True)
        ]
    )
    model = Remainder.fit(space, points.shape[1], bank[:nt], bank[nt:held])
    if model is None:
        return None
    return model.scores(bank)
