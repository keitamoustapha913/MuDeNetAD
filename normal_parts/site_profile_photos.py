"""Train a missing-part classifier with full and partial image removals."""

import cv2 as cv
import numpy as np

from . import site_profile_erasure as erasure
from . import site_profile_texture as texture


def edits(image, background, segment, scale):
    """Replace the distal half, proximal half and whole segment, in that order."""
    start, end = segment
    middle = (start + end) / 2
    for a, b in ((middle, end), (middle, start), (start, end)):
        mask = np.zeros(image.shape[:2], "B")
        cv.line(
            mask,
            tuple(np.rint(a).astype(int)),
            tuple(np.rint(b).astype(int)),
            1,
            round(2 * scale),
        )
        edited = image.copy()
        edited[mask > 0] = background[mask > 0]
        yield edited


def samples(images, points, pairs, background, scale, predict, detail):
    """Keep the other component's axis fixed while rerunning both feature extractors."""
    rows = []
    for image, pts, pair in zip(images, points, pairs, strict=True):
        for anchor, hidden in (pair, pair[::-1]):
            axis = anchor.copy().astype(float)
            direction = axis[1] - axis[0]
            axis[0] += 0.65 * scale * direction / np.linalg.norm(direction)
            batch = []
            for edited in edits(image, background, hidden, scale):
                batch.append(
                    np.concatenate(
                        [
                            erasure.describe(channel, axis, image.shape[:2], scale)
                            for channel in (predict(edited), detail(edited, pts))
                        ]
                    )
                )
            rows.append(batch)
    return np.stack(rows).transpose(1, 0, 2)


def augment(rows, rng):
    """Perturb map strengths independently without moving their spatial support."""
    gains = rng.uniform(0.9, 1.1, (len(rows), 2, 1)).astype("f")
    perturbed = (rows.reshape(len(rows), 2, -1) * gains).reshape(rows.shape)
    return np.concatenate([rows, perturbed])


def train(intact, erased, photos, seed):
    distal, proximal, whole = photos
    controls = [
        intact,
        erasure.dim(intact, erased),
        texture.dropout(intact, erased),
        distal,
        proximal,
    ]
    rng = np.random.default_rng(seed)
    present = augment(np.concatenate(controls), rng)
    absent = augment(np.tile(whole, (len(controls), 1)), rng)
    score = erasure.learn(present, absent, seed)
    return score, np.percentile(score(whole), 5)
