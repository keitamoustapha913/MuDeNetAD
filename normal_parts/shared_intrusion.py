"""Look for new materials and exposed background using healthy reference photos."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from . import enclosure_damage as enclosure
from .mobile_counts import gray_image


def indices(image):
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype(np.int32))
    y = (b + g * 2 + r) // 16
    u = ((b - g) // 2 + 48).clip(0, 95)
    v = ((r - g) // 2 + 48).clip(0, 95)
    return (y * 96 + u) * 96 + v


class Palette:
    def __init__(self, train, valid):
        unseen = np.ones(64 * 96 * 96, bool)
        for im in train:
            unseen[indices(im)] = False
        self.lookup = (
            distance_transform_edt(unseen.reshape(64, 96, 96)).astype("f").ravel()
        )
        self.limit = np.max([self.scores(im).max((1, 2)) for im in valid], 0)

    def scores(self, im):
        d = self.lookup[indices(im)]
        return np.stack([cv.blur(d, (s, s)) for s in (5, 17)])

    def options(self, im):
        maps = self.scores(im)
        out = {}
        for name, field, limit in zip(
            ("fine", "coarse"), maps, self.limit, strict=True
        ):
            if field.max() <= limit:
                continue
            y, x = np.unravel_index(field.argmax(), field.shape)
            for i in (1, 3, 5):
                mask = maps[0] > field.max() * i / 10
                _, labels = cv.connectedComponents(mask.astype("B"))
                ids = labels[field > 0.8 * field[y, x]]
                out[name + str(i)] = np.isin(labels, np.unique(ids[ids > 0]))
        return out


class Exposure:
    @classmethod
    def learn(cls, train, valid, seed):
        sample = [gray_image(im) for im in train[:32]]
        if not enclosure.eligible(sample):
            return None
        fit = enclosure.fit_normal(
            [gray_image(im) for im in train], [gray_image(im) for im in valid], seed
        )
        return cls(fit) if fit is not None else None

    def __init__(self, fit):
        self.fit = fit

    def options(self, image):
        cut, *args = self.fit
        obs = enclosure.observe(gray_image(image), cut)
        if obs is None:
            return {}
        result = enclosure.propose(obs, *args)
        if result is None:
            return {}
        return {
            key: cv.resize(
                v.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for key, v in zip(("depth", "net"), result[1], strict=True)
            if v.any()
        }


def choose(areas, prior, eligible):
    area = areas.get("coarse1", 0)
    fine = areas.get("fine1", 0)
    support = 17**2
    if eligible:
        if (
            area >= support
            and (fine or area >= 1.5 * support)
            and prior < max(2 * area, 16 * support)
        ):
            return "coarse1"
        if not prior and "net" in areas:
            return "net"
    elif (
        not prior
        and area >= support
        and fine >= 0.5 * area
        and areas.get("fine3", 0) >= 0.5 * fine
    ):
        return "coarse1"
    return None


class IntrusionReview:
    def __init__(self, prior, palette, exposure):
        self.prior = prior
        self.palette = palette
        self.exposure = exposure

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_cell_detail import CellReview

        return cls(
            CellReview.learn(train, valid, seed),
            Palette(train, valid),
            Exposure.learn(train, valid, seed),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.exposure is None and prior.any():
            return prior
        options = self.palette.options(image)
        if self.exposure is not None and not prior.any():
            options.update(self.exposure.options(image))
        key = choose(
            {k: m.sum() for k, m in options.items()},
            prior.sum(),
            self.exposure is not None,
        )
        return options.get(key, prior)
