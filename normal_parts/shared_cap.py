"""Review the wider ends of aligned parts for a change in surface finish."""

import cv2 as cv
import numpy as np

from moving_modes import classify, prepare

from .site_end_surface import fit, scores


def views(image, space, centers):
    parts = space.extract(image)[1]
    labels = classify(parts, centers, space.radius)
    for part, k in zip(parts, labels, strict=True):
        if not k:
            continue
        _, length, _, center, axis, _ = part
        side = np.array([-axis[1], axis[0]])
        y, x = np.mgrid[-24:25, :38]
        grid = (
            center
            - length / 2 * axis
            + (x[..., None] * axis + y[..., None] * side) * (space.radius / 17)
        ).astype("f")
        crop = cv.remap(image, grid[4:-4, :36], None, cv.INTER_LINEAR)
        yield crop, grid


def spread(crop):
    return float(np.ptp(crop[:, :28].mean((0, 1))))


def outline(shape, grid, pad):
    points = grid[[4 - pad, 4 - pad, 44 + pad, 44 + pad], [0, 31 + pad, 31 + pad, 0]]
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(points).astype("i"), 1) > 0


class Cap:
    @classmethod
    def learn(cls, train, valid, seed):
        data = prepare(train)
        if data is None:
            return None
        self = cls()
        self.space, self.centers = data[:2]
        bank, cal = [
            [z for im in images for z, _ in views(im, self.space, self.centers)]
            for images in (train, valid)
        ]
        if not bank or not cal:
            return None
        self.model = fit(np.stack(bank), 28, seed)
        self.limit = scores(self.model, np.stack(cal)).max(0).clip(1e-6)
        self.color = np.median([spread(z) for z in bank])
        return self

    def options(self, image):
        rows = list(views(image, self.space, self.centers))
        if not rows:
            return
        measures = scores(self.model, np.stack([z for z, _ in rows])) / self.limit
        for key, response in (
            ("near", measures[:, 0]),
            ("net", measures[:, 1]),
            ("both", measures.min(1)),
        ):
            i = response.argmax()
            if response[i] <= 1:
                continue
            crop, grid = rows[i]
            for pad in (0, 2, 4):
                m = outline(image.shape[:2], grid, pad)
                yield key + str(pad), (float(response[i]), m)
                if spread(crop) <= self.color:
                    yield "neutral" + key + str(pad), (float(response[i]), m)


def select(prior, options, method="selected"):
    key = "neutralboth2" if method == "selected" else method
    if key not in options or (method == "selected" and prior > 2 * options[key][1]):
        return None
    return key


class CapReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_stub import StubReview

        prior = StubReview.learn(train, valid, seed)
        return cls(
            prior,
            Cap.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        return options[key][1]
