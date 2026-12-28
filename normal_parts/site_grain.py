"""Check for unpredictable fine texture where the existing detector is silent."""

from dataclasses import dataclass

from .site_interior import crops
from .site_roughness import Roughness, measure, residual_kernel


def views(images, support):
    return [crop for im in images for _, crop in crops(im, support)]


def calibrate(support, training, validation, seed, width, kernel):
    def features(images):
        return [measure(c, width, kernel)[:2] for c in images]

    return Roughness.calibrate(
        support, features(training), features(validation), seed, width, kernel
    )


@dataclass
class Grain:
    narrow: Roughness
    wide: Roughness
    names = ("grain_narrow", "grain_wide", "grain_agreement")

    @property
    def support(self):
        return self.narrow.support

    @classmethod
    def learn(cls, support, train, val, seed):
        if support is None:
            return None
        return cls.fit(support, views(train, support), views(val, support), seed)

    @classmethod
    def fit(cls, support, training, validation, seed):
        if not len(training) or not len(validation):
            return None
        kernel = residual_kernel(training, seed)
        return cls(
            *(
                calibrate(support, training, validation, seed, w, kernel)
                for w in (9, 17)
            )
        )

    def options(self, image, prior):
        if prior.any():
            return [prior] * len(self.names)
        return self.inspect(list(crops(image, self.support)), prior)

    def inspect(self, components, prior):
        small, broad = [
            model.inspect(components, prior)[-1] for model in (self.narrow, self.wide)
        ]
        return [small, broad, small & broad]
