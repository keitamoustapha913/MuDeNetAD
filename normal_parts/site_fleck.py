"""Identify departures from the distribution of healthy surface embeddings."""

import cv2 as cv
import numpy as np
import torch

from . import site_bruise as br

LAYERS = {
    "local": slice(16),
    "context": slice(16, 40),
    "hidden": slice(40, None),
    "all": slice(None),
}


@torch.no_grad()
def embed(net, cubes):
    for x in torch.from_numpy(cubes).split(16):
        local = net.first(x.permute(0, 3, 1, 2).float() / 128 - 1)
        c = net.context(local)
        context = torch.nn.functional.interpolate(
            c, size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        joined = torch.cat([local, context], 1)
        hidden = net.head[:-1](joined)
        yield torch.cat([local, context, hidden], 1).permute(0, 2, 3, 1).numpy()


def inner(radius=16):
    y, x = np.mgrid[:48, :48]
    return (x - 23.5) ** 2 + (y - 23.5) ** 2 < radius**2


def transform(bank):
    mean = bank.mean(0)
    vals, vec = np.linalg.eigh(np.cov(bank.T))
    basis = np.float32(vec / np.sqrt(vals + 0.001 * max(vals[-1], 1e-9)))
    return mean, basis


def projection(field, p, r, shape, fraction=1 / 3):
    blurred = cv.blur(field, (3, 3))
    peak = np.where(inner(), blurred, -np.inf).argmax()
    _, labels = cv.connectedComponents(
        np.uint8(blurred > blurred.flat[peak] * fraction)
    )
    component = labels == labels.flat[peak]
    scale = 2 * r / 48
    matrix = np.array(
        [[scale, 0, p[0] - 23.5 * scale], [0, scale, p[1] - 23.5 * scale]]
    )
    return (
        cv.warpAffine(np.uint8(component), matrix, shape[::-1], flags=cv.INTER_NEAREST)
        > 0
    )


def calibrate(v, pts):
    return float(pts[:, :-1, 2].min()), float(
        max(cv.blur(a, (3, 3))[inner()].max() for row in v for a in row)
    )


def propose(v, pts, r, shape, limits, fraction=1 / 3):
    out = np.zeros(shape, bool)
    floor, peak = limits
    for field, p in zip(v, pts[:-1], strict=True):
        if p[2] >= floor and cv.blur(field, (3, 3))[inner()].max() > peak:
            out |= projection(field, p, r, shape, fraction)
    return out


def components(net, images, points, r, training=False):
    cubes = np.concatenate(
        [br.crops(im, p, r) for im, p in zip(images, points, strict=True)]
    )
    if training:
        return np.concatenate(
            [a[:, inner(16)][:, ::13] for a in embed(net, cubes)]
        ).reshape(-1, 56)
    return np.concatenate([a[:, inner(20)] for a in embed(net, cubes)])


def distances(state, q, count):
    mean, basis = state
    out = np.zeros((len(q), 48, 48), "f")
    out[:, inner(20)] = np.linalg.norm((q - mean) @ basis, axis=-1)
    return out.reshape(count, -1, 48, 48)


def learn(train, val, seed, layer="hidden"):
    selection = LAYERS[layer]
    detector = br.learn_landmarks(train, seed, refine=True)
    if not hasattr(detector, "radius"):
        return lambda images: [np.zeros(im.shape[:2], bool) for im in images]
    r = round(detector.radius * max(train.shape[1:3]) / 96)

    def locate(images):
        return np.stack([np.column_stack(detector.locate(im)) for im in images])

    points = locate(train)
    net = br.train_surface(train, points, r, seed)
    state = transform(components(net, train, points, r, True)[:, selection])

    def analyze(images):
        pts = locate(images)
        q = components(net, images, pts, r)
        return distances(state, q[:, :, selection], len(images)), pts

    limits = calibrate(*analyze(val))

    def inspect(images):
        fields, pts = analyze(images)
        return [
            propose(v, p, r, im.shape[:2], limits)
            for v, p, im in zip(fields, pts, images, strict=True)
        ]

    return inspect
