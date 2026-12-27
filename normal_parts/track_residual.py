"""Recognize damage inside a moving patch in its own coordinates."""

import cv2 as cv
import numpy as np

from .data import pose, translate
from .discovery import appearance_modes
from .mode_band import Band
from .mode_tracks import detail, locate


def extract(z, part):
    x, y, s = locate(detail(z), part.ref, part.box)
    x, y = int(x), int(y)
    w, h = part.dims
    return (x, y, s), z[y : y + h, x : x + w]


def scales(x):
    return np.dstack([cv.blur(x, (k, k)) for k in (3, 7, 13)]).astype("f")


class Profile:
    def __init__(self, part, train, labels, val):
        self.part = part
        crops = np.stack([extract(z, part)[1] for z in train])
        self.mean = []
        self.std = []
        for i in np.unique(labels):
            x = np.stack([scales(a) for a in crops[labels == i]])
            self.mean.append(x.mean(0))
            self.std.append(x.std(0))
        self.mean = np.stack(self.mean)
        self.std = np.stack(self.std)
        self.diff = self.mean.std(0).mean(2)
        self.limits = np.max([self.match(extract(z, part)[1])[1] for z in val], 0)
        self.limits = self.limits.clip(1e-6)
        d = self.diff.copy()
        h, w = d.shape
        d[: h // 8] = d[-(h // 8) :] = 0
        d[:, : w // 8] = d[:, -(w // 8) :] = 0
        x, y, w, h = cv.boundingRect(np.uint8(d > d.max() * 0.3))
        self.icons = self.mean[:, y : y + h, x : x + w, :3].copy()
        self.floor = min(self.recognize(extract(z, part)[1])[0] for z in val)

    def recognize(self, crop):
        a = cv.blur(crop, (3, 3)).astype("f")
        if self.icons.size == 0 or any(
            s < t for s, t in zip(a.shape, self.icons.shape[1:], strict=True)
        ):
            return 0.0, 0
        return max(
            (float(cv.matchTemplate(a, r, cv.TM_CCOEFF_NORMED).max()), i)
            for i, r in enumerate(self.icons)
        )

    def match(self, crop):
        a = scales(crop)
        errors = np.abs(a - self.mean) / (self.std + 6)
        maps = errors.reshape(*errors.shape[:3], 3, 3).mean(4).max(3)
        scores = np.stack([cv.blur(m, (7, 7)) for m in maps])
        cost = (scores**2).mean((1, 2))
        k = cost.argmin()
        return k, np.array([scores[k].max(), cost[k]]), scores[k]


class Residual:
    def __init__(self, tracks, aligned, val, seed):
        self.tracks = tracks
        registered = [translate(im, pose(im, tracks.template)) for im in val]
        labels = appearance_modes(aligned, seed)
        self.parts = [Profile(p, aligned, labels, registered) for p in tracks.parts]
        self.band = Band.learn(tracks, aligned, labels, seed)
        self.main = max(self.parts, key=lambda p: p.diff.max())

    def options(self, im):
        shift = pose(im, self.tracks.template)
        z = translate(im, shift)
        out = {}
        stats = []
        for p in self.parts:
            (x, y, s), crop = extract(z, p.part)
            h, w = crop.shape[:2]
            k, cost, field = p.match(crop)
            if p is self.main and self.band is not None:
                similarity, identity = p.recognize(crop)
                bands = self.band.options(z, identity)
                out.update(bands)
                stats.append([similarity, p.floor])
                if similarity >= p.floor * 0.95:
                    out.update({"known_" + key: v for key, v in bands.items()})
                if cost[0] > p.limits[0] * 1.5:
                    best = max(p.recognize(np.rot90(crop, i))[0] for i in [1, 2, 3])
                    if best > max(similarity + 0.1, p.floor * 0.95):
                        rotated = np.zeros(z.shape[:2], bool)
                        rotated[y : y + h, x : x + w] = True
                        out["rotated"] = rotated
            stats.append([int(k), float(s), *(cost / p.limits).tolist()])
            if s < p.part.low * 0.75:
                continue
            for cut in (1, 1.25, 1.5):
                if cost[0] < cut * p.limits[0]:
                    continue
                for threshold in (1.5, 2, 2.5):
                    mask = field > threshold
                    canvas = out.setdefault(
                        f"{cut}_{threshold}", np.zeros(z.shape[:2], bool)
                    )
                    canvas[y : y + h, x : x + w] |= mask
        return stats, {
            k: translate(v.astype("uint8"), tuple(-a for a in shift)) > 0
            for k, v in out.items()
        }


SELECTED = "rotated+known_band_0.5+1.5_2+band_0.5"


class ResidualInspector:
    """Refine a prior prediction only when patch position and extent are normal."""

    def __init__(self, prior, model, layer):
        self.prior = prior
        self.model = model
        self.layer = layer

    @classmethod
    def learn(cls, prior, layer, aligned, val, seed):
        if layer is None or not layer.tracks.parts:
            return cls(prior, None, None)
        return cls(prior, Residual(layer.tracks, aligned, val, seed), layer)

    def predict(self, im):
        if self.model is not None:
            _, opts = self.model.options(im)
            if (
                opts
                and "clear" not in self.model.tracks.options(im)
                and "change" not in self.layer.options(im)
            ):
                for key in SELECTED.split("+"):
                    if key in opts:
                        return opts[key]
        return self.prior.predict(im)
