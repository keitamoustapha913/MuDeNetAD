"""Learn absence from joint visibility and texture, including recognition failures."""

import cv2 as cv
import numpy as np

from . import site_profile_erasure as erasure
from . import site_template_completion


def texture(image, points, inner, width, resolution):
    """Retain local contrast away from the border and known compact objects."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    detail = abs(gray - cv.blur(gray, (5, 5)))
    centers = (points[:-1, :2] + 0.5) * image.shape[1::-1] / [256, 192] - 0.5
    keep = inner.astype("B")
    for center in np.rint(centers).astype(int):
        cv.circle(keep, tuple(center), round(1.08 * width), 0, -1)
    return cv.resize(detail * keep, resolution[::-1], interpolation=cv.INTER_AREA) / 16


def examples(visible, detail, pairs, shape, scale):
    channels = [
        erasure.examples(maps, pairs, shape, scale) for maps in (visible, detail)
    ]
    intact, edited = zip(*channels, strict=True)
    return np.concatenate(intact, 1), np.concatenate(edited, 1)


def dropout(intact, edited):
    """The detector missed a component but the underlying texture is intact."""
    split = edited.shape[1] // 2
    return np.concatenate([edited[:, :split], intact[:, split:]], 1)


def train(intact, edited, seed):
    controls = np.concatenate(
        [intact, erasure.dim(intact, edited), dropout(intact, edited)]
    )
    score = erasure.learn(controls, np.tile(edited, (3, 1)), seed)
    return score, np.percentile(score(edited), 5)


def fit(
    selected,
    pairs,
    indices,
    val,
    records,
    result,
    scale,
    visibility,
    seed,
    *,
    photo_training=None,
):
    if indices is None or not len(val) or not len(selected) or scale <= 0:
        return None
    if pairs.shape[1:] != (2, 2, 2) or np.any(
        np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2) == 0
    ):
        return None
    points, limit, radius, _, _ = result
    shape = val.shape[1:3]
    region = site_template_completion.enclosure(points[0], radius, shape)
    width = max(1, round(radius * shape[1] / 256))
    inner = cv.erode(region.astype("B"), np.ones((2 * width - 1,) * 2, "B")) > 0
    if not inner.any():
        return None
    validation, predict = visibility

    def detail(image, pts):
        return texture(image, pts, inner, width, validation.shape[1:])

    maps = (
        detail(image, points[0][i]) for image, i in zip(selected, indices, strict=True)
    )
    intact, edited = examples(map(predict, selected), maps, pairs, shape, scale)
    if photo_training is None:
        score, floor = train(intact, edited, seed)
    else:
        from . import site_profile_photos

        background = np.median(photo_training[::9], axis=0).astype("B")
        photos = site_profile_photos.samples(
            selected,
            points[0][list(indices)],
            pairs,
            background,
            scale,
            predict,
            detail,
        )
        score, floor = site_profile_photos.train(intact, edited, photos, seed)
        edited = photos[-1]

    def features(image, pts, probability, record):
        axis = record[2][0, 24, [5, -1]]
        return np.concatenate(
            [
                erasure.describe(channel, axis, shape, scale)
                for channel in (probability, detail(image, pts))
            ]
        )

    healthy = np.stack(
        [
            features(*row)
            for row in zip(val, points[1], validation, records, strict=True)
        ]
    )
    cutoff = max(floor, score(healthy).max())
    if np.median(score(edited)) <= cutoff:
        return None

    def review(i, image, record):
        pts = points[2][i]
        if not pts[-1, 2] <= limit < pts[-2, 2]:
            return None
        row = features(image, pts, predict(image), record)
        return region if score(row[None])[0] > cutoff else None

    return review
