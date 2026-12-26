"""Learn when a low-gradient region crossing a warning edge is extraneous."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def segments(image, mask):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    size = mask.sum()
    if size < 32 or w * h > size * 5:
        return
    d = round(np.sqrt(size))
    box = np.s_[max(0, y - d) : y + h + d, max(0, x - d) : x + w + d]
    prior = mask[box]
    gray = cv.cvtColor(image[box], cv.COLOR_BGR2GRAY).astype("f")
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    grad = cv.magnitude(cv.Sobel(smooth, -1, 1, 0), cv.Sobel(smooth, -1, 0, 1))
    dist = cv.distanceTransform(np.uint8(prior), cv.DIST_L2, 5)
    scale = max(1, np.percentile(grad, 90))
    for level in np.unique(np.percentile(grad, [35, 45, 55])):
        _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(grad <= level))
        inside = np.bincount(labels[prior], minlength=len(stats))
        for j in np.flatnonzero(
            (inside > size * 0.025) & (inside < size * 0.5) & (stats[:, 4] > inside * 2)
        ):
            if not j:
                continue
            part = (labels == j) & prior
            outer = (labels == j) & ~prior
            border = (
                (cv.dilate(np.uint8(part), np.ones((3, 3), np.uint8)) > 0)
                & prior
                & ~part
            )
            if not border.any():
                continue
            rows = [
                part.sum() / size,
                part.sum() / stats[j, 4],
                dist[part].max() / d,
                dist[part].mean() / d,
                border.sum() / part.sum(),
                level / scale,
            ]
            kernel = np.ones((3, 3), np.uint8)
            outside = (cv.dilate(np.uint8(part), kernel) > 0) & ~prior
            rim = (cv.dilate(np.uint8(~prior), kernel) > 0) & part
            if not outside.any() or not rim.any():
                continue
            rows.extend(
                [
                    rim.sum() / part.sum(),
                    outside.sum() / border.sum(),
                    np.mean(outer[outside]),
                    np.mean(grad[border]) / (1 + np.mean(grad[outside])),
                ]
            )
            for a in [part, outer, border, prior & ~part, rim, outside]:
                rows.extend([gray[a].mean(), gray[a].std(), grad[a].mean() / scale])
            yield box, part, rows


def components(train):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    for im in train:
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        _, bright = cv.threshold(gray, 0, 1, cv.THRESH_OTSU)
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            cv.morphologyEx(bright, cv.MORPH_CLOSE, kernel)
        )
        possible = np.flatnonzero(
            (stats[:, 4] > gray.size * 0.002) & (stats[:, 4] < gray.size * 0.04)
        )
        yield im, labels, stats, possible[possible > 0]


def samples(train, seed):
    rng = np.random.default_rng(seed)
    for im, labels, stats, possible in components(train):
        for i in rng.permutation(possible)[:3]:
            x, y, w, h, area = stats[i]
            margin = round(np.sqrt(area))
            box = np.s_[
                max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin
            ]
            truth = labels[box] == i
            tile = im[box].copy()
            # Vary contrast so the network cannot rely on absolute brightness.
            if rng.random() < 0.7:
                tile[truth] = np.clip(
                    tile[truth] * rng.uniform(0.15, 0.95) + rng.uniform(0, 40), 0, 255
                )
            dist = cv.distanceTransform(np.uint8(~truth), cv.DIST_L2, 5)
            field = cv.resize(
                rng.standard_normal((5, 5)).astype("f"),
                truth.shape[::-1],
                interpolation=cv.INTER_CUBIC,
            )
            inner = cv.distanceTransform(np.uint8(truth), cv.DIST_L2, 5)
            for prompt in [
                truth,
                truth | (dist < margin * (0.08 + 0.18 * field)),
                inner > margin * 0.1,
            ]:
                for window, part, features in segments(tile, prompt):
                    yield features, 1 - truth[window][part].mean()


class Spill:
    @classmethod
    def learn(cls, train, seed):
        data = list(samples(train, seed))
        if not data:
            return None
        x, y = [
            torch.tensor(np.asarray(a), dtype=torch.float32)
            for a in zip(*data, strict=True)
        ]
        obj = cls()
        obj.mean = x.mean(0)
        obj.std = x.std(0, unbiased=False).clamp(min=1e-4)
        x = (x - obj.mean) / obj.std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.shape[1], 32),
                nn.SiLU(),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for _ in range(500):
                idx = torch.randint(len(x), (128,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[idx])[:, 0], y[idx]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        obj.net = net.eval()
        return obj

    @torch.no_grad()
    def response(self, image, prior):
        result = np.zeros_like(prior, dtype="f")
        for box, part, row in segments(image, prior):
            x = torch.tensor(row, dtype=torch.float32)
            p = self.net((x - self.mean) / self.std).sigmoid().item()
            result[box][part] = np.maximum(result[box][part], p)
        return result


def coherence(im, prior):
    x, y, w, h = cv.boundingRect(np.uint8(prior))
    mask = prior[y : y + h, x : x + w]
    gray = cv.cvtColor(im[y : y + h, x : x + w], cv.COLOR_BGR2GRAY).astype("f")
    band = gray - cv.GaussianBlur(gray, (0, 0), 2)
    norm = np.sqrt(cv.blur(band**2, (11, 11)) + 4)
    signal = (band / norm) * mask
    power = np.abs(np.fft.rfft2(signal)) ** 2
    freq = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    return power[freq >= 0.1].max(initial=0) / (1 + np.sum(signal**2))


def examples(train):
    for im, labels, stats, possible in components(train):
        for i in possible:
            x, y, w, h, _ = stats[i]
            window = np.s_[y : y + h, x : x + w]
            yield coherence(im[window], labels[window] == i)


def fit(train, seed):
    strengths = list(examples(train))
    if not strengths:
        return None
    model = Spill.learn(train, seed)
    if model is not None:
        model.limit = np.percentile(strengths, 90)
    return model


def correct(model, image, prior, *, protect=True):
    if model is None or not prior.any():
        return prior
    # Skip the spectrum if segments() would reject the entire mask.
    _, _, w, h = cv.boundingRect(np.uint8(prior))
    size = prior.sum()
    if size < 32 or w * h > size * 5 or coherence(image, prior) <= model.limit:
        return prior
    proposal = model.response(image, prior) > 0.5
    return remove_core(prior, proposal) if protect else prior & ~proposal


def remove_core(prior, proposal):
    """Preserve the two-pixel margin of the 5x5 gradient smoothing kernel."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(proposal & prior))
    if len(stats) < 2:
        return prior
    largest = labels == (1 + stats[1:, 4].argmax())
    core = cv.erode(np.uint8(largest | ~prior), np.ones((5, 5), np.uint8))
    return prior & ~core.astype(bool)


class SpillInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .consensus_band import CompletedInspector

        prior = CompletedInspector.learn(train, val, seed)
        return cls(prior, fit(train, seed) if prior.route == "mobile" else None)

    def predict(self, image):
        return correct(self.model, image, self.prior.predict(image))
