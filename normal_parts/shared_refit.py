"""Refit broken components at native resolution before completing the missing end."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_fragments as sf
from . import shared_ridge as previous


def template(parts, images):
    samples = []
    for im in images:
        z, labels, stats, centers = sf.components(im, parts.threshold)
        largest = np.argsort(stats[:, 4])[-parts.count :]
        if len(largest) < parts.count:
            continue
        j = largest[parts.count // 2]
        samples.append((im, z, labels, j + 1, centers[j]))
    if not samples:
        return None
    size = int(np.ceil(np.sqrt(parts.typical)))
    bank = sf.align_bank(
        samples, 2 * int(np.ceil(2 * np.sqrt(parts.typical))) + 2 * (size // 4 + 1) + 1
    )
    avg = np.quantile(bank, 0.65, axis=0)
    body = np.where(avg[:, :, 0] > parts.threshold, avg[:, :, 0], 0.0)
    if not body.any():
        return None
    y, x = np.indices(body.shape)
    extension = (
        (avg[:, :, 1] > parts.light)
        & (x > np.where(body)[1].max())
        & (abs(y - len(body) // 2) <= size // 4)
    )
    if not extension.any():
        return None
    return bank, body, extension


def refine(crop, mat, body, angles):
    size = body.shape[::-1]

    def sample(m):
        return cv.warpAffine(crop, m, size, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

    y, x = np.where(sample(mat) > 0)
    if not len(y):
        return None
    center = (float(x.mean()), float(y.mean()))
    energy = np.sqrt(np.square(body).sum(0).cumsum())
    best = None
    for angle in angles:
        rot = cv.getRotationMatrix2D(center, float(angle), 1)
        mapping = mat @ np.vstack([cv.invertAffineTransform(rot), [0, 0, 1]])
        observed = sample(mapping).astype(float) / 255
        overlap = (observed * body).sum(0).cumsum()
        similarity = overlap / np.maximum(energy * np.linalg.norm(observed), 1)
        cut = similarity.argmax()
        if best is None or similarity[cut] > best[0]:
            best = (similarity[cut], mapping, cut, observed)
    return best


@dataclass
class Refit:
    parts: sf.Fragments
    boxes: list
    body: np.ndarray
    extension: np.ndarray
    decoder: tuple | None

    @classmethod
    def learn(cls, parts, boxes, images, seed=None):
        if parts is None or not boxes or not len(images):
            return None
        data = template(parts, images)
        if data is None:
            return None
        bank, body, extension = data
        decoder = None
        if seed is not None:
            decoder = sf.train(
                bank, body, extension, parts.threshold, parts.light, seed
            )
        return cls(parts, boxes, body, extension, decoder)

    @torch.no_grad()
    def options(self, image, prior):
        result = dict.fromkeys(("prior", "fixed", "decoder", "complete"), prior)
        if not prior.any():
            return result
        score, match = self.parts.match(image)
        if score <= self.parts.limit or match is None or match[1] >= 0:
            return result
        mat, _, _, crop = match
        shift = len(self.parts.body) // 2 - (len(self.body) // 2) / 2
        full = mat.copy()
        full[:, 2] += full[:, :2] @ [shift, shift]
        full[:, :2] /= 2
        box = max(self.boxes, key=lambda box: crop[box].sum())
        allowed = np.zeros_like(prior, dtype="B")
        allowed[box] = 1
        side = 2 * int(np.sqrt(self.parts.typical) / 2) + 1
        allowed = cv.dilate(allowed, np.ones((side, side), "B")) > 0
        for key, angles in (("fixed", [0]), ("complete", np.arange(-8, 8.5, 0.5))):
            fit = refine(crop, full, self.body, angles)
            if fit is None:
                continue
            _, mapping, cut, observed = fit
            mask = self.extension | (
                (self.body > 0) & (np.arange(len(self.body)) > cut)
            )

            def project(region, m=mapping):
                return (
                    cv.warpAffine(region.astype("f"), m, prior.shape[::-1]) > 0.35
                ) & allowed

            proposal = project(mask)
            if proposal.any():
                result[key] = proposal
            if key == "complete" and self.decoder is not None:
                net, inp, out = self.decoder
                prob = np.zeros_like(self.body)
                prob[out] = (
                    net(torch.tensor(observed[inp], dtype=torch.float32))
                    .sigmoid()
                    .numpy()
                )
                result["decoder"] = project(prob)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    refit: Refit | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        if base.ridge is None or base.base.surface is None:
            return cls(base, None)
        return cls(
            base, Refit.learn(base.ridge.model.parts, base.base.surface.boxes, images)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.refit is None
            else self.refit.options(image, prior)["complete"]
        )
