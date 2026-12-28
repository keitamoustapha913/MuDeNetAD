"""Recheck otherwise silent predictions with reconstruction and neighborhood errors."""

from dataclasses import dataclass

import numpy as np

from . import site_manifold as surface
from . import site_surround as context
from .site_crowd import locate


def patches(images, points, radius):
    return context.neighborhoods(
        np.stack(
            [context.crops(im, p, radius) for im, p in zip(images, points, strict=True)]
        )
    )


@dataclass
class CenterReview:
    names = (
        "center_max",
        "center_robust",
        "center_neighbors",
        "center_agree",
        "center_tight",
    )
    crowd: object
    recon: object
    net: object
    floor: float
    weak: float
    maximum: float
    robust: float
    limits: dict

    @classmethod
    def learn(cls, model, train, val, seed):
        if model is None:
            return None
        c = model.crowd
        t, v = locate(c.detector, train), locate(c.detector, val)
        recon = surface.Reconstruction.learn(
            surface.observations(train, t, c.radius), seed
        )
        net = context.fit_network(patches(train[::2], t[::2], c.radius), seed)
        errors = recon.maps(surface.observations(val, v, c.radius))["reconstruct"]
        fields = context.scores([net], patches(val, v, c.radius))
        return cls.calibrate(c, recon, net, v, errors, fields)

    @classmethod
    def calibrate(cls, c, recon, net, v, errors, fields):
        peaks = [surface.peak(f, 10)[0] for f in errors.reshape(-1, 32, 32)]
        return cls(
            c,
            recon,
            net,
            np.percentile(v[:, :-1, 2], 1),
            np.percentile(v[:, -2, 2], 25),
            max(peaks),
            np.percentile(peaks, 99),
            context.limits(fields.reshape(-1, 32, 32)),
        )

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        c = self.crowd
        points = locate(c.detector, [im])
        errors = self.recon.maps(surface.observations([im], points, c.radius))[
            "reconstruct"
        ]
        fields = context.scores([self.net], patches([im], points, c.radius))
        return self.review(prior, points[0], errors, fields)

    def review(self, prior, points, errors, fields):
        out = [prior.copy() for name in self.names]

        def project(field, p, anchor, fraction):
            return surface.project(
                field, p, self.crowd.radius, prior.shape, anchor, fraction
            )

        for i, (p, error, f) in enumerate(
            zip(points[:-1], errors, fields, strict=True)
        ):
            if p[2] < self.floor:
                continue
            peak = surface.peak(error, 10)
            if peak[0] > self.maximum:
                out[0] |= project(error, p, peak, 0.25)
            if peak[0] > self.robust:
                mask = project(error, p, peak, 0.25)
                for result in out[1:4]:
                    result |= mask
                out[4] |= project(error, p, peak, 0.35)
                continue
            anchors = [context.strongest(f, w) for w in self.limits]
            active = [
                a
                for a, t in zip(anchors, self.limits.values(), strict=True)
                if a[0] > t
            ]
            for anchor in active:
                patch = project(f, p, anchor, 0.65)
                out[2] |= patch
                if i < len(points) - 2 or (len(active) >= 2 and p[2] >= self.weak):
                    out[3] |= patch
                    out[4] |= project(f, p, anchor, 0.75)
        return out
