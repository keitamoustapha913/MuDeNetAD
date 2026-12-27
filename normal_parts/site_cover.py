"""Find locally missing texture relative to nearby healthy responses."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import quiet_patch

METHODS = ("plain", "local", "detail", "relative", "joint", "small")


def detail(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return cv.blur(np.abs(gray - cv.blur(gray, (7, 7))), (33, 33))[::4, ::4]


@torch.no_grad()
def response(image, state):
    center, spread, net = state
    x = quiet_patch.features(quiet_patch.texture(image), center, spread)
    return net(torch.from_numpy(x)).squeeze(-1).numpy()


def pool(field, width):
    return cv.blur(np.maximum(field - 3, 0), (width, width))


def outline(field, peak, shape):
    y, x = peak
    hot = cv.morphologyEx(np.uint8(field > 3), cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    _, labels = cv.connectedComponents(hot)
    i, j = np.where(hot)
    if not len(i):
        return np.zeros(shape, bool)
    idx = np.argmin((i - y) ** 2 + (j - x) ** 2)
    blob = labels == labels[i[idx], j[idx]]
    full = cv.resize(np.uint8(blob), shape[::-1], interpolation=cv.INTER_NEAREST)
    return cv.dilate(full, np.ones((15, 15), "B")) > 0


@dataclass
class Cover:
    state: tuple
    baseline: dict
    weights: dict
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        state = quiet_patch.fit([quiet_patch.texture(im) for im in train[::4]], seed)
        rough = np.median([detail(im) for im in train[::4]], 0)
        weights = {}
        baseline = {}
        held = [response(im, state) for im in train[1::4]]
        for width in (3, 13):
            peak = np.maximum.reduce([pool(f, width) for f in held])
            baseline[width] = 1 + cv.dilate(peak, np.ones((7, 7), "B"))
            weights[width] = cv.blur(
                np.minimum(1, rough / max(float(np.median(rough)), 1e-6)),
                (width, width),
            )
        weights["relative"] = cv.blur(rough / np.exp(state[0][:, :, 0]), (13, 13))
        model = cls(state, baseline, weights, {})
        for im in val:
            for name, q in model.maps(response(im, state)).items():
                model.limits[name] = max(model.limits.get(name, 0.0), float(q.max()))
        if not model.limits:
            raise ValueError("Missing validation photos")
        return model

    def maps(self, field):
        plain = pool(field, 13)
        local = plain / self.baseline[13]
        return {
            "plain": plain,
            "local": local,
            "detail": local * self.weights[13],
            "relative": local * self.weights["relative"],
            "small": pool(field, 3) / self.baseline[3] * self.weights[3],
        }

    def proposals(self, image):
        field = response(image, self.state)
        maps = {k: q / max(self.limits[k], 1e-6) for k, q in self.maps(field).items()}
        maps["joint"] = np.minimum(maps["detail"], maps["relative"])
        out = {}
        for name, q in maps.items():
            if q.max() > 1:
                out[name] = (
                    float(q.max()),
                    outline(
                        field, np.unravel_index(q.argmax(), q.shape), image.shape[:2]
                    ),
                )
        return out

    def predict(self, image, prior, *, material_route):
        if not material_route or prior.any():
            return prior
        opts = self.proposals(image)
        return opts["joint"][1] if "joint" in opts else prior
