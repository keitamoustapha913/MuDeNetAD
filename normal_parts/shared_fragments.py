"""Learn partial silhouettes from repeated healthy components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_contrast as previous
from .shared_territories import Territories, quantize


def contrast(im):
    a, b, c = cv.split(im)
    return cv.max(cv.max(a, b), c) - cv.min(cv.min(a, b), c)


def components(image, threshold):
    z = contrast(image)
    _, labels, stats, centers = cv.connectedComponentsWithStats(
        (z > threshold).astype("B")
    )
    return z, labels, stats[1:], centers[1:]


def align_bank(samples, side):
    bank = []
    mid = side // 2
    for image, z, labels, j, cen in samples:
        y, x = np.where(labels == j)
        points = np.column_stack([x, y]).astype("f")
        axis = cv.PCACompute(points, mean=None)[1][0]
        rot = cv.getRotationMatrix2D(
            tuple(cen), float(np.degrees(np.arctan2(axis[1], axis[0]))), 1
        )
        rot[:, 2] += mid - cen
        layer = np.dstack([z * (labels == j), cv.cvtColor(image, cv.COLOR_BGR2GRAY)])
        crop = cv.warpAffine(layer, rot, (side, side))
        # Face the brighter continuation of the principal axis to the right.
        line = crop[mid - 2 : mid + 3, :, 1]
        if line[: mid // 2].mean() > line[-(mid // 2) :].mean():
            crop = crop[:, ::-1]
        bank.append(crop)
    return np.stack(bank)


def hypotheses(body, extension):
    h, w = body.shape
    x = np.arange(w)
    cols = np.where(body > 0)[1]
    lo, hi = cols.min(), cols.max()
    variants = []
    for side in (-1, 1):
        for cut in range(lo + 1, hi):
            sample = body * ((x - cut) * side >= 0)
            ratio = sample.sum() / body.sum()
            if not 0.2 < ratio < 0.87:
                continue
            y, u = np.where(sample > 0)
            cen = np.array([u.mean(), y.mean()])
            for deg in range(0, 360, 5):
                mat = cv.getRotationMatrix2D(tuple(cen), deg, 1)
                mat[:, 2] += w // 2 - cen
                a = cv.warpAffine(sample, mat, (w, h))
                b = cv.warpAffine(extension, mat, (w, h))
                variants.append(
                    (a / np.linalg.norm(a), b / max(b.sum(), 1), mat, side, cut)
                )
    return tuple(np.stack(col) for col in zip(*variants))


@torch.random.fork_rng(devices=[])
def train(bank, body, extension, threshold, light, seed):
    torch.manual_seed(seed)
    side = bank.shape[1]
    z = torch.tensor(bank[:, :, :, 0], dtype=torch.float32) / 255
    target = (z > threshold / 255) | torch.tensor(
        (bank[:, :, :, 1] > light) & (extension > 0)
    )
    cols = np.where(body > 0)[1]
    inp = torch.tensor(cv.dilate((body > 0).astype("B"), np.ones((5, 5), "B")) > 0)
    out = inp | torch.tensor(extension > 0)
    net = nn.Sequential(
        nn.Linear(int(inp.sum()), 64), nn.SiLU(), nn.Linear(64, int(out.sum()))
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(300):
        idx = torch.randint(len(z), (64,))
        hidden = (
            torch.arange(side)[None, None, :]
            < torch.randint(int(cols.min() + 1), int(cols.max()), (64, 1, 1))
        ) ^ (torch.rand(64, 1, 1) < 0.5)
        pred = net((z[idx] * ~hidden)[:, inp])
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, (target[idx] & hidden)[:, out].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), inp.numpy(), out.numpy()


@dataclass
class Fragments:
    count: int
    threshold: float
    typical: float
    low: float
    high: float
    body: np.ndarray
    extension: np.ndarray
    poses: tuple
    decoder: tuple
    background: float
    light: float
    limit: float

    @classmethod
    def learn(cls, layout, images, valid, seed):
        if layout is None or not len(images) or not len(valid):
            return None
        colors = images[:, ::4, ::4]
        selected = layout.weights[quantize(colors)] > 0
        if not selected.any():
            return None
        threshold = np.median(np.ptp(colors[selected], 1)) / 3
        n = layout.count
        samples = []
        sizes = []
        for im in images:
            z, labels, stats, centers = components(im, threshold)
            ids = np.argsort(stats[:, 4])[-n:]
            if len(ids) != n:
                continue
            sizes.extend(stats[ids, 4])
            j = ids[n // 2]
            samples.append((im, z, labels, j + 1, centers[j]))
        if len(samples) < len(images) * 0.8:
            return None
        typical = np.median(sizes)
        if not 24 <= typical <= 1400 or np.std(sizes) > 0.15 * typical:
            return None
        side = 2 * int(np.ceil(2 * np.sqrt(typical))) + 1
        bank = align_bank(samples, side)
        avg = np.median(bank, axis=0).astype("f")
        body = avg[:, :, 0] * (avg[:, :, 0] > threshold)
        if not body.any():
            return None
        bg = np.median(avg[:, :, 1])
        light = bg + 0.15 * (np.median(avg[:, :, 1][body > 0]) - bg)
        ext = (
            (np.arange(side) > np.where(body > 0)[1].max()) & (avg[:, :, 1] > light)
        ).astype("f")
        if not ext.any():
            return None
        # Work on a smaller aligned grid to search rotations and train completion.
        small = side // 2 | 1
        bank = np.stack(
            [cv.resize(im, (small, small), interpolation=cv.INTER_AREA) for im in bank]
        )
        body = cv.resize(body, (small, small), interpolation=cv.INTER_AREA)
        body[body < threshold] = 0
        ext = cv.resize(ext, (small, small), interpolation=cv.INTER_AREA)
        ext = (ext > 0.3).astype("f")
        if not body.any() or not ext.any():
            return None
        poses = hypotheses(body, ext)
        if not poses:
            return None
        decoder = train(bank, body, ext, threshold, light, seed)
        model = cls(
            n,
            threshold,
            typical,
            0.25 * typical,
            min(min(sizes), 0.8 * typical),
            body,
            ext,
            poses,
            decoder,
            bg,
            light,
            0,
        )
        for im in valid:
            stats = components(im, threshold)[2]
            if len(stats) < n:
                return None
            model.high = min(model.high, np.sort(stats[:, 4])[-n])
        if model.high <= model.low:
            return None
        model.limit = 0.75
        return model

    def match(self, im):
        z, labels, stats, centers = components(im, self.threshold)
        ids = np.argsort(stats[:, 4])[-self.count :]
        if len(ids) != self.count:
            return 0, None
        j = ids[0]
        if not self.low < stats[j, 4] < self.high:
            return 0, None
        side = len(self.body)
        size = (side, side)
        origin = centers[j] - 2 * (side // 2)
        shift = np.column_stack([np.eye(2) * 2, origin])

        def crop(a):
            return cv.warpAffine(
                a, shift, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            ).astype("f")

        piece = crop(z * (labels == j + 1))
        if not piece.any():
            return 0, None
        gray = crop(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
        bright = np.clip(
            (gray - cv.blur(gray, (5, 5))) / max(self.light - self.background, 1), 0, 1
        )
        bodies, extensions, mats, sides, cuts = self.poses
        shape = bodies.reshape(len(bodies), -1) @ (
            piece.ravel() / np.linalg.norm(piece)
        )
        support = extensions.reshape(len(bodies), -1) @ bright.ravel()
        scores = shape + 0.35 * (support - 0.5) * (sides > 0)
        k = scores.argmax()
        M = mats[k] * 2
        M[:, 2] += origin
        return float(scores[k]), (M, sides[k], cuts[k], z * (labels == j + 1))

    @torch.no_grad()
    def options(self, im, prior):
        result = dict.fromkeys(("prior", "template", "complete"), prior)
        score, match = self.match(im)
        if score <= self.limit or match is None:
            return result
        M, side, cut, z = match
        size = len(self.body)
        seen = cv.warpAffine(
            z, M, (size, size), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        net, inp, out = self.decoder
        learned = np.zeros_like(self.body)
        learned[out] = (
            net(torch.tensor(seen[inp], dtype=torch.float32) / 255).sigmoid().numpy()
        )
        missing = ((self.body > 0) & ((np.arange(size) - cut) * side < 0)) | (
            (self.extension > 0) & (side < 0)
        )
        for name, mask in [("template", missing), ("complete", learned)]:
            region = cv.warpAffine(mask.astype("f"), M, prior.shape[::-1]) > 0.35
            if region.any():
                result[name] = region
        return result


def find_layout(model):
    while model is not None:
        layout = getattr(model, "layout", None)
        if isinstance(layout, Territories):
            return layout
        model = getattr(model, "base", None)
    return None


@dataclass
class Inspector:
    base: previous.Inspector
    fragments: Fragments | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Fragments.learn(find_layout(base), images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.fragments is None
            else self.fragments.options(image, prior)["complete"]
        )
