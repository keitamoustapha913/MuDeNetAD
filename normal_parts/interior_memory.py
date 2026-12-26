"""Compare patches around neural landmarks to normal examples at two scales."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .material_neighbors import select


def describe(image):
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype("f")
    size = (image.shape[1] // 4, image.shape[0] // 4)

    def sample(a):
        return cv.resize(a, size, interpolation=cv.INTER_AREA)

    mean = sample(lab)
    energy = sample(lab**2)
    features = [mean]
    for width in (3, 7):
        context = cv.blur(mean, (width, width))
        spread = np.sqrt(np.maximum(cv.blur(energy, (width, width)) - context**2, 0))
        features.extend((mean - context, np.log1p(spread)))
    return np.dstack(features)


def region(detector, image, radius, shape):
    mask = np.zeros(shape, np.uint8)
    for center in detector.locate(image)[0][:-1]:
        cv.circle(
            mask, tuple(np.rint(center / 4 - 0.5).astype(int)), round(radius / 4), 1, -1
        )
    return mask > 0


@dataclass
class InteriorMemory:
    detector: object
    radius: float
    scale: np.ndarray
    index: object
    limits: dict
    support: np.ndarray | None = None
    robust: bool = False

    @classmethod
    def learn(
        cls,
        train,
        val,
        detector,
        radius,
        seed,
        *,
        restrict=False,
        frequency=0.0,
        robust=False,
    ):
        data = []
        counts = np.zeros((train.shape[1] // 4, train.shape[2] // 4), int)
        for image in train:
            features = describe(image)
            mask = region(detector, image, radius, features.shape[:2])
            counts += mask
            data.append(features[mask][::8])
        x = np.concatenate(data)
        scale = x.std(0).clip(0.01)
        cv.setRNGSeed(seed)
        index = cv.flann_Index(
            np.ascontiguousarray(x / scale), {"algorithm": 1, "trees": 4}
        )
        model = cls(
            detector,
            radius,
            scale,
            index,
            {},
            counts > frequency * len(train) if restrict else None,
        )
        model.robust = robust
        peaks = np.stack([model.fields(im).max((0, 1)) for im in val])
        model.limits = {
            str(q): np.quantile(peaks, q, axis=0).tolist() for q in (0.95, 1.0)
        }
        return model

    def fields(self, image):
        features = describe(image)
        mask = region(self.detector, image, self.radius, features.shape[:2])
        if self.support is not None:
            mask &= self.support
        field = np.zeros(mask.shape, "f")
        if not mask.any():
            return np.zeros((*mask.shape, 3), "f")
        _, d = self.index.knnSearch(
            np.ascontiguousarray(features[mask] / self.scale), 3, params={"checks": 64}
        )
        field[mask] = d.mean(1)
        if self.robust:
            filtered = cv.medianBlur(field, 5)
            return np.dstack([cv.blur(filtered, (w, w)) for w in (1, 3, 7)])
        return np.dstack([cv.blur(field, (w, w)) for w in (1, 3, 7)])

    def masks(self, image):
        fields = self.fields(image)
        return {
            f"{q}_{w}_{fraction}": select(
                fields[:, :, i], limits[i], image.shape[:2], fraction
            )
            for q, limits in self.limits.items()
            for i, w in enumerate((1, 3, 7))
            for fraction in (0.25, 0.5)
        }


@dataclass
class MemoryInspector:
    prior: object
    memory: InteriorMemory | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .core_surface import CoreInspector

        prior = CoreInspector.learn(train, val, seed)
        if prior.local is None:
            return cls(prior, None)
        return cls(
            prior,
            InteriorMemory.learn(
                train,
                val,
                prior.local.detector,
                prior.local.radius,
                seed,
                restrict=True,
                frequency=0.05,
                robust=True,
            ),
        )

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.memory is None or previous.any():
            return previous
        return self.memory.masks(image)["0.95_7_0.5"]
