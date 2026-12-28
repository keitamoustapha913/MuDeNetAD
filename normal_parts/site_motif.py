"""Find pixels on moving parts that predict the appearance of surrounding material."""

import cv2 as cv
import numpy as np
import torch

from .data import translate
from .mode_tracks import locate
from .site_displacement import observe
from .site_inset import aligned, extract, put


def patches(inner, images):
    data = []
    for im in images:
        row = aligned(im, inner.obj)
        patch = extract(row, inner.part, inner.ref)[0]
        color = row[2][inner.obj.core].mean(0)
        data.append((patch.copy(), color))
    return tuple(np.stack(a) for a in zip(*data))


def learn_pixels(images, labels, split, seed):
    mean = images[:split].mean(0, dtype="f")
    residual = images - mean
    bias = np.median(residual[:, ::3, ::3], axis=(1, 2), keepdims=True)
    x = torch.from_numpy((residual - bias) / 64)
    refs = torch.stack(
        [x[:split][labels[:split] == i].mean(0) for i in np.unique(labels[:split])],
        dim=2,
    )
    y = torch.as_tensor(labels, dtype=torch.long)
    groups = int(y[:split].max()) + 1
    noise = torch.from_numpy(bias[:split].reshape(split, 3).std(0) / 64)
    bank = refs.flatten(0, 1)
    flat = x[:split].flatten(1, 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(3, 24), torch.nn.SiLU(), torch.nn.Linear(24, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(250):
            i = torch.randint(split, (2048,))
            j = torch.randint(flat.shape[1], i.shape)
            pixels = flat[i, j] + torch.randn(len(i), 3) * noise
            loss = torch.nn.functional.cross_entropy(
                net((pixels[:, None] - bank[j]).abs()).squeeze(-1), y[i]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    # Compare against a diagonal Gaussian likelihood with the same jitter scale.
    direct, learned = [], []
    with torch.no_grad():
        for im, group in zip(x[split:], labels[split:], strict=True):
            delta = (im[:, :, None] - refs).abs()
            fixed = -0.5 * (delta / noise.clamp_min(1 / 64)).square().sum(-1)
            direct.append(fixed.softmax(-1)[..., group].numpy())
            learned.append(net(delta).squeeze(-1).softmax(-1)[..., group].numpy())
    return tuple(
        select(np.stack(values), labels[split:], groups) for values in (direct, learned)
    )


def select(correct, labels, groups):
    confidence = np.mean([correct[labels == i].mean(0) for i in range(groups)], axis=0)
    scores = np.rint(confidence * 255).astype("B")
    threshold = cv.threshold(scores, 0, 255, cv.THRESH_OTSU)[0]
    mask = (scores > threshold) & (confidence > 1 / groups)
    _, regions = cv.connectedComponents(mask.astype("B"))
    edges = np.unique(np.r_[regions[0], regions[-1], regions[:, 0], regions[:, -1]])
    return mask & ~np.isin(regions, edges), confidence


def envelope(material, template, horizontal):
    axis = int(horizontal)
    indices = np.flatnonzero(material.any(1 - axis))
    coord = np.ogrid[: material.shape[0], : material.shape[1]][axis]
    return (template > 0.5) & (coord >= indices.min()) & (coord <= indices.max())


class Motif:
    names = ("motif_exposed", "motif_variation", "motif_distance", "motif_neural")

    @classmethod
    def learn(cls, move, train, val, seed):
        if move is None:
            return None
        inner = move.blend.imprint.inner
        images, colors = patches(inner, [*train, *val])
        return cls.fit(move, images, colors, len(train), seed)

    @classmethod
    def fit(cls, move, images, colors, split, seed):
        b = move.blend
        obj = b.imprint.inner.obj
        distance = np.linalg.norm(colors[:, None] - obj.centers, axis=-1)
        labels = distance.argmin(1)
        for values in (labels[:split], labels[split:]):
            if len(np.unique(values)) != len(obj.centers):
                return None
        self = cls()
        self.move = move
        self.limit = distance.min(1).max()
        (self.direct, _), (self.mask, self.confidence) = learn_pixels(
            images, labels, split, seed
        )
        self.region = envelope(b.material, obj.template, b.horizontal)
        return self

    def options(self, im, prior):
        keep = [prior] * len(self.names)
        move = self.move
        b = move.blend
        if prior.sum() < b.material.sum():
            return keep
        color, label, point, score, shift = observe(b, im)
        if score < move.floor or move.identities(color)[-1] == label:
            return keep
        inner = b.imprint.inner
        view, _, z = aligned(im, inner.obj)
        surface = self.region.copy()
        for part, (mask, pad) in b.frames:
            if part is inner.part:
                x, y = point
            else:
                x, y, strength = locate(view, part.ref, part.box)
                if strength < part.floor:
                    return keep
            surface &= ~put(surface.shape, mask, int(x) - pad, int(y) - pad)
        distance = np.linalg.norm(
            inner.obj.centers - z[inner.obj.core].mean(0), axis=-1
        )
        known = distance.min() <= self.limit
        outlines = [surface]
        for motif in (inner.variable, self.direct, self.mask):
            outlines.append(
                surface | put(surface.shape, motif, *point) if known else surface
            )
        if not (translate(prior.astype("B"), shift).astype(bool) & surface).any():
            return keep
        return [
            translate(m.astype("B"), tuple(-v for v in shift)) > 0 for m in outlines
        ]
