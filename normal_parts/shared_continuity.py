"""Learn normal continuity of a path between two recurring regions."""

import numpy as np
from scipy.ndimage import median_filter

from .island_appearance import discover
from .linked import chroma, supports


def ridge(im, b, width):
    l, r = np.rint(b[:, 0] + np.array([0.5, -0.5]) * width).astype(int)
    if not 0 <= l < r <= im.shape[1]:
        return None
    patch = im[:, l:r]
    c = chroma(patch)
    j = np.arange(r - l)
    z = patch[c.argmax(0), j].astype("f")
    a = np.median(z - z.mean(1, keepdims=True), 0)
    if a @ a < 1:
        return None
    f = patch.astype("f")
    f = (f - f.mean(2, keepdims=True)) @ a / (a @ a)
    y = np.arange(len(f))[:, None]
    m = f > 0.5
    n = m.sum(0)
    center = (m * y).sum(0) / n.clip(1)
    return (l, center, n, m) if n.any() else None


def clean(r, d):
    _l, y, n, m = r
    x = np.arange(len(y))
    ok = n > 0
    if not ok.any():
        return
    ref = median_filter(np.interp(x, x[ok], y[ok]), 2 * d + 1)
    rows = np.arange(len(m))[:, None]
    keep = m & (abs(rows - ref) < 2 * d)
    count = keep.sum(0)
    center = (rows * keep).sum(0) / count.clip(1)
    center[count == 0] = ref[count == 0]
    return center, count


def vals(r, d):
    y, n = clean(r, d)
    return np.stack([np.diff(y, prepend=y[0]), n - d], 1)[2 * d : -2 * d] / d


def render(r, d, ids):
    ids = np.asarray(ids)
    if not len(ids):
        return
    l, y, _n, m = r
    a, b = int(ids.min()), int(ids.max())
    if a <= 2 * d or b >= len(y) - 2 * d - 1 or b - a + 1 > len(ids) * 1.5:
        return
    center, count = clean(r, d)
    u, v = np.median(center[a - d : a]), np.median(center[b + 1 : b + 1 + d])
    pad = max(round(d / 5), round((d - (b - a + 1)) / 2))
    left, right = a - pad, b + pad + 1
    rows = np.arange(len(m))[:, None]
    line = np.linspace(u, v, right - left)
    if right - left <= 3 * d:
        area = (rows >= min(u, v) - d / 2) & (rows <= max(u, v) + d / 2)
        area = np.broadcast_to(area, (len(m), right - left)).copy()
    else:
        area = abs(rows - line) <= d / 2
        if count[a : b + 1].mean() > d:
            observed = m[:, left:right]
            if abs(u - v) < d:
                area = observed & (abs(rows - line) > d / 2)
            else:
                area = observed
    return l + left, area, abs(u - v)


class Continuity:
    @classmethod
    def learn(cls, train, valid, seed, *, control=False):
        if not len(train) or not len(valid):
            return None
        layout = discover(train)
        if layout is None or layout[2] != 2:
            return None
        sample = train[:: max(1, len(train) // 24)]
        delta = np.median(
            [
                abs(np.diff(supports(im, *layout[:2])[:, :2], axis=0)[0])
                for im in sample
            ],
            0,
        )
        self = cls()
        self.layout = layout
        self.turn = int(delta.argmax())
        images = [np.rot90(im, self.turn) for group in (train, valid) for im in group]
        boxes = [supports(im, *layout[:2]) for im in images]
        if any(len(b) != 2 for b in boxes):
            return None
        boxes = np.stack(boxes)
        n = len(train)
        self.width = float(np.median(boxes[:n, :, 2]))
        if np.min(boxes[:, 1, 0] - boxes[:, 0, 0]) < 1.5 * self.width:
            return None
        paths = [ridge(im, b, self.width) for im, b in zip(images, boxes, strict=True)]
        if any(r is None for r in paths):
            return None
        d = self.d = round(float(np.median([np.median(r[2]) for r in paths[:n]])))
        if d < 2 or min(len(r[1]) for r in paths) <= 10 * d:
            return None
        samples = [vals(r, d) for r in paths]
        self.bounds = np.percentile(np.concatenate(samples), [0, 100], axis=0)
        self.net = None
        if control:
            from .shared_continuity_control import logits, synth

            self.net = synth(samples[:n], d, seed)
            self.limit = max(logits(z, self.net).max() for z in samples)
        return self

    def options(self, image):
        im = np.rot90(image, self.turn)
        b = supports(im, *self.layout[:2])
        if len(b) != 2:
            return
        r = ridge(im, b, self.width)
        d = self.d
        if r is None or len(r[1]) <= 4 * d:
            return
        z = vals(r, d)
        low, high = self.bounds
        tests = {"range": ((z < low) | (z > high)).any(1)}
        if self.net is not None:
            from .shared_continuity_control import logits

            tests["neural"] = logits(z, self.net) > self.limit
        for method, unusual in tests.items():
            ids = np.flatnonzero(unusual) + 2 * d
            result = render(r, d, ids)
            if result is None:
                continue
            left, area, jump = result
            if not area.any():
                continue
            mask = np.zeros(im.shape[:2], bool)
            mask[:, left : left + area.shape[1]] = area
            mask = np.rot90(mask, -self.turn)
            yield method, mask
            # Only replace an existing warning for clear loss of color or
            # two overlapping fragments that continue at different heights.
            l, y, _, _ = r
            peaks = chroma(im[:, l : l + len(y)]).max(0)
            count = clean(r, d)[1][ids]
            if (
                np.median(count) == 0 and np.median(peaks[ids]) < 0.5 * np.median(peaks)
            ) or (np.median(count) > d and jump >= d):
                yield method + "_replace", mask


def choose(area, options, method="range"):
    key = "range" if method == "empty" else method
    if area and method != "empty":
        key += "_replace"
    return key if key in options and (not area or method != "empty") else None


class ContinuityReview:
    def __init__(self, prior, model):
        self.prior, self.model = prior, model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_attachment import AttachmentReview

        return cls(
            AttachmentReview.learn(train, valid, seed),
            Continuity.learn(train, valid, seed),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        opts = dict(self.model.options(image))
        return opts.get(choose(prior.sum(), opts), prior)
