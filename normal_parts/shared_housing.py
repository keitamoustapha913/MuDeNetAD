"""Align recurring paired supports and learn where their surfaces are damaged."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_gap_extent as previous
from .linked import basis, modes, supports
from .shared_attachment import Attachment


def frame(box, side, half):
    """Map a local crop to the image with both inward edges facing right."""
    u, v = basis(box)
    return np.column_stack(
        (u * (1 - 2 * side), v, box[:2] - u * (1 - 2 * side) * half[0] - v * half[1])
    )


def sample(image, box, side, half):
    mat = frame(box, side, half)
    y, x = np.mgrid[-half[1] : half[1] + 1, -half[0] : half[0] + 1]
    xy = box[:2] + x[:, :, None] * mat[:, 0] + y[:, :, None] * mat[:, 1]
    return cv.remap(image, xy.astype("f"), None, cv.INTER_LINEAR)


def align(v, ref):
    """Refine the support pose using color contrast, retaining coarse pose on failure."""
    if ref is None:
        return v, np.eye(2, 3, dtype="f")

    def contrast(im):
        return np.ptp(im, axis=2).astype("f")

    try:
        _, mat = cv.findTransformECC(
            contrast(ref),
            contrast(v),
            np.eye(2, 3, dtype="f"),
            cv.MOTION_EUCLIDEAN,
            (3, 30, 0.0001),
            None,
            5,
        )
    except cv.error:
        mat = np.eye(2, 3, dtype="f")
    return cv.warpAffine(
        v, mat, v.shape[1::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    ), mat


def template(patches):
    initial = np.median(patches, 0).astype("B")
    return np.median([align(v, initial)[0] for v in patches], 0).astype("B")


def color(v):
    """Return peak intensity, channel range and mean intensity."""
    a = v.astype("f")
    return np.stack([a.max(2), np.ptp(a, axis=2), a.mean(2)], 2)


def reference(group):
    a = np.stack([color(v) for v in group])
    med = np.median(a, 0)
    std = a.std(0)
    support = (med[:, :, 0] > med[:, :, 0].max() / 2) & (
        std[:, :, 0] < med[:, :, 0] / 4
    )
    return med, std, support


def data(v, ref):
    med, std, _ = ref
    d = color(v) - med
    z = d / (std + 8)
    a = np.dstack([z, d / 50, med / 128, std / 32])
    return np.dstack(
        [a, cv.blur(z, (5, 5)), cv.blur(z, (11, 11)), cv.blur(np.abs(z), (11, 11))]
    )


def simulate(v, mask, rng):
    y, x = np.argwhere(mask)[rng.integers(mask.sum())]
    a = np.zeros(mask.shape, "B")
    u, w = rng.integers(4, 26, size=2)
    cv.ellipse(
        a, (int(x), int(y)), (int(u), int(w)), float(rng.uniform(0, 180)), 0, 360, 1, -1
    )
    level = rng.choice([rng.integers(0, 100), rng.integers(170, 256)])
    c = np.full(3, level) if rng.random() < 0.7 else rng.integers(256, size=3)
    alpha = cv.GaussianBlur(a.astype("f"), (0, 0), rng.uniform(0.4, 2)) * rng.uniform(
        0.45, 1
    )
    return (v + (c - v) * alpha[:, :, None]).astype("B"), a > 0


@torch.random.fork_rng(devices=[])
def train(rows, refs, seed):
    rng = np.random.default_rng(seed)
    points = []
    for i, v in rows:
        ref = refs[i]
        m = ref[2]
        for _ in range(2):
            w, t = simulate(v, m, rng)
            a = data(w, ref)
            for label in (True, False):
                ids = np.flatnonzero(m & (t == label))
                if len(ids):
                    x = a.reshape(-1, a.shape[-1])[rng.choice(ids, 128)]
                    points.append(
                        np.column_stack([x, np.full(len(x), float(label), "f")])
                    )
    x = torch.from_numpy(np.concatenate(points))
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.size(1) - 1, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(600):
        b = x[torch.randint(len(x), (1024,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(b[:, :-1])[:, 0], b[:, -1]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def signal(v, ref):
    """Return brightness, local mismatch, stable color and unrestricted color scores."""
    med, std, m = ref
    a = color(v)
    z = (a - med) / (std + 8)
    kernel = np.ones((11, 11), "B")
    local = np.maximum(a - cv.dilate(med, kernel), cv.erode(med, kernel) - a) / (
        cv.dilate(std, kernel) + 8
    )
    return np.stack(
        [
            cv.blur(x, (9, 9)) * m
            for x in [
                z[:, :, 2],
                local.max(2),
                np.abs(z[:, :, 1])
                * (cv.erode(med[:, :, 1], kernel) > med[:, :, 1].max() * 0.65),
                np.abs(z[:, :, 1]),
            ]
        ]
    )


@torch.no_grad()
def neural(v, ref, net):
    x = data(v, ref)
    m = ref[2]
    q = np.zeros_like(m, "f")
    q[m] = net(torch.from_numpy(x[m]))[:, 0].numpy()
    return q


def grow(seeds, region):
    """Keep only connected areas that touch a calibrated warning."""
    if not seeds.any():
        return seeds
    _, labels = cv.connectedComponents((region | seeds).astype("B"))
    return np.isin(labels, np.unique(labels[seeds]))


def masks(v, ref, net, limits):
    z = signal(v, ref) / limits[:4, None, None]
    q = neural(v, ref, net)
    raw = cv.blur(np.maximum(q, 0), (9, 9)) * ref[2]
    alarm = z[:3].max(0) > 1
    return {
        "color": z[3] > 1,
        "neural": grow(raw > limits[4], q > 0),
        "direct": grow(alarm, z.max(0) > 0.55),
        "joint": grow(alarm, q > 0),
    }


@dataclass
class Housing:
    attachment: Attachment
    half: tuple
    sizes: np.ndarray
    templates: list
    refs: list
    net: nn.Module
    limits: np.ndarray

    @classmethod
    def learn(cls, images, valid, seed, *, refine=True):
        model = Attachment.learn(images, valid, seed)
        if model is None:
            return None
        train_count = 2 * len(images)
        items = []
        for image in [*images, *valid]:
            im = np.rot90(image, model.turn)
            boxes = supports(im, *model.layout[:2])
            if len(boxes) != 2:
                return None
            items.extend((im, b, j) for j, b in enumerate(boxes))
        sizes = modes(np.array([b[3] for _, b, _ in items[:train_count]]))
        if not len(sizes):
            return None
        half = (round(model.width * 0.6), round(sizes.max() / 2 + model.width * 0.12))
        patches = [
            (abs(sizes - b[3]).argmin(), sample(im, b, j, half)) for im, b, j in items
        ]

        def group(rows, i):
            return [v for j, v in rows[:train_count] if j == i]

        templates = [
            template(group(patches, i)) if refine else None for i in range(len(sizes))
        ]
        rows = [(i, align(v, templates[i])[0]) for i, v in patches]
        refs = [reference(group(rows, i)) for i in range(len(sizes))]
        if any(not ref[2].any() for ref in refs):
            return None
        net = train(rows[:train_count], refs, seed)
        peaks = []
        for i, v in rows:
            values = signal(v, refs[i]).max((1, 2))
            raw = cv.blur(np.maximum(neural(v, refs[i], net), 0), (9, 9)) * refs[i][2]
            peaks.append(np.r_[values, raw.max()])
        return cls(
            model, half, sizes, templates, refs, net, np.maximum(np.max(peaks, 0), 1e-6)
        )

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "color", "neural", "direct", "joint"), prior)
        if prior.any():
            return out
        im = np.rot90(image, self.attachment.turn)
        boxes = supports(im, *self.attachment.layout[:2])
        if len(boxes) != 2:
            return out
        for side, box in enumerate(boxes):
            i = abs(self.sizes - box[3]).argmin()
            patch = sample(im, box, side, self.half)
            v, mat = align(patch, self.templates[i])
            transform = frame(box, side, self.half) @ np.vstack([mat, [0, 0, 1]])
            for key, mask in masks(v, self.refs[i], self.net, self.limits).items():
                if mask.any():
                    restored = (
                        cv.warpAffine(
                            mask.astype("B"),
                            transform,
                            im.shape[1::-1],
                            flags=cv.INTER_NEAREST,
                        )
                        > 0
                    )
                    out[key] = out[key] | np.rot90(restored, -self.attachment.turn)
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    housing: Housing | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Housing.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.housing is None
            else self.housing.options(image, prior)["joint"]
        )
