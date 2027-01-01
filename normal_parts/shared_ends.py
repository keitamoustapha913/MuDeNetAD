"""Learn whether the narrow end of a recurring component has been bent or cut."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import grid_extension as ext
from . import shared_additions as previous
from . import shared_fragments as sf
from .shared_site_tip import fit


def orientations(parts):
    s = len(parts.body)
    t = []
    for d in range(0, 360, 3):
        mat = cv.getRotationMatrix2D((s // 2, s // 2), d, 1)
        b = cv.warpAffine(parts.body, mat, (s, s))
        t.append((mat, b.ravel() / max(np.linalg.norm(b), 1e-6)))
    return [np.stack(k) for k in zip(*t)]


def align(im, parts, poses):
    z, labels, st, c = sf.components(im, parts.threshold)
    mats, shapes = poses
    s = len(parts.body)
    ids = np.argsort(st[:, 4])[-parts.count :]
    ids = ids[(st[ids, 4] > 0.75 * parts.typical) & (st[ids, 4] < 1.25 * parts.typical)]
    out = []
    for j in ids:
        x, y, w, h, _ = st[j]
        cx, cy = c[j]
        crop = z[y : y + h, x : x + w] * (labels[y : y + h, x : x + w] == j + 1)
        a = np.array([[2, 0, cx - x - 2 * (s // 2)], [0, 2, cy - y - 2 * (s // 2)]])
        piece = cv.warpAffine(
            crop, a, (s, s), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        ).astype("f")
        scores = shapes @ (piece.ravel() / (np.linalg.norm(piece) + 1e-6))
        k = scores.argmax()
        mat = mats[k] * 2
        mat[:, 2] += c[j] - 2 * (s // 2)
        starts = np.where(parts.extension > 0)[1]
        start = starts.min()
        width = s - start + 5
        mat[:, 2] += mat[:, :2] @ [start, s // 2 - width // 2]
        right = cv.warpAffine(
            im, mat, (width, width), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        rev = mat.copy()
        rev[:, 2] += rev[:, :2] @ [-2 * (start - s // 2), 0]
        rev[:, 0] *= -1
        left = cv.warpAffine(
            im, rev, (width, width), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        )
        out.append((scores[k], (mat, rev), (right, left)))
    return out


def straight(crops):
    b, _, r = crops.astype("f").transpose(3, 0, 1, 2)
    z = np.minimum((r - 35) / 38, (r - b) / 16).clip(0, 1)
    a = np.arange(1, z.shape[2] - 5)
    y = (
        z.shape[1] // 2
        + np.arange(-3, 4)[:, None, None]
        + np.arange(-2, 3)[None, :, None] * a / a[-1]
    )
    return z[:, np.rint(y).astype(int), a].mean(-1).max((1, 2))


def direction(crops):
    strengths = [np.median(ext.strength(crops[:, i])) for i in range(2)]
    if max(strengths) < 0.6 or abs(strengths[0] - strengths[1]) < 0.2:
        return None
    return int(np.argmax(strengths))


@dataclass
class Ends:
    parts: sf.Fragments
    poses: tuple
    side: int
    detector: torch.nn.Module
    decoder: torch.nn.Module
    limits: np.ndarray

    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, parts, images, valid, seed):
        if parts is None or not len(valid) or not parts.extension.any():
            return None
        width = len(parts.body) - np.where(parts.extension > 0)[1].min() + 5
        if width < 13:
            return None
        poses = orientations(parts)
        examples = [
            ends
            for im in images
            for score, _, ends in align(im, parts, poses)
            if score > 0.9
        ]
        if len(examples) < len(images) or not examples:
            return None
        bank = np.stack(examples)
        side = direction(bank)
        if side is None:
            return None
        crops = bank[:, side].copy()
        model = cls(
            parts,
            poses,
            side,
            ext.train_detector(crops, seed).eval(),
            fit(crops, seed),
            np.zeros(2),
        )
        for im in valid:
            for j, (score, *_) in enumerate(model.rank(im)):
                model.limits[j] = max(model.limits[j], score)
        return model

    @torch.no_grad()
    def rank(self, im):
        rows = align(im, self.parts, self.poses)
        if not rows:
            return []
        crops = np.stack([r[2][self.side] for r in rows])
        back = ext.strength(np.stack([r[2][1 - self.side] for r in rows]))
        quality = np.array([r[0] for r in rows])
        inputs = torch.from_numpy(ext.features(crops))
        logits = self.detector(inputs).numpy()
        margin = logits[:, 1:].max(1) - logits[:, 0]
        signal = straight(crops)
        valid = (quality >= 0.8) & ((quality >= 0.97) | (back < 0.9))
        scores = np.stack([margin, margin + 20 * (0.87 - signal)])
        scores[:, ~valid] = -np.inf
        scores[1, signal > 0.9] = -np.inf
        probs = (
            self.decoder(inputs)[:, 3:].sigmoid().reshape(-1, *crops.shape[1:3]).numpy()
        )
        return [
            (s[j], rows[j][1][self.side], crops[j], probs[j])
            for s in scores
            for j in [s.argmax()]
        ]

    def options(self, im, prior):
        result = dict.fromkeys(("prior", "network", "geometry", "complete"), prior)
        if prior.sum() > 20:
            return result
        for j, (score, mat, crop, prob) in enumerate(self.rank(im)):
            if score <= self.limits[j]:
                continue
            if j:
                shape = ext.masks_for(crop, mat / 2, prior.shape)[2]
                if shape.sum() >= 24:
                    result["geometry"] = prior | shape
            mask = cv.warpAffine(prob, mat, prior.shape[::-1]) > 0.5
            if mask.sum() >= 24:
                result["complete" if j else "network"] = prior | mask
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    ends: Ends | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Ends.learn(base.base.fragments, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.ends is None else self.ends.options(image, prior)["complete"]
        )
