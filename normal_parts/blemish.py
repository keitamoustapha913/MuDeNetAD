"""Learn local surface changes in a recurring material region."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .materials import compartments
from .surface_choice import select


def region(train, seed=42):
    """Select by held-out synthetic damage recognition across candidate materials."""
    return select(train, seed)


def smoothest(train):
    """Historical selection control for the surface choice experiment."""
    _, parts = compartments(train)
    if len(parts) < 2:
        return None
    samples = []
    for im in train[::8]:
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        detail = cv.absdiff(gray, cv.blur(gray, (7, 7)))
        samples.append([detail[m].mean() for m in parts])
    return parts[np.mean(samples, 0).argmin()]


def features(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    detail = [
        np.uint8(np.clip((gray.astype("f") - cv.blur(gray, (w, w))) * s + 128, 0, 255))
        for w, s in [(5, 6), (17, 3)]
    ]
    return np.dstack([im, *detail])


def corrupt(patch, other, rng):
    n = len(patch)
    support = np.zeros((n, n), "f")
    center = tuple(map(int, rng.integers(n // 4, n * 3 // 4, 2)))
    w = int(rng.integers(7, n // 2))
    h = int(rng.integers(2, w + 1))
    cv.ellipse(support, center, (w, h), rng.uniform(0, 180), 0, 360, 1, -1)
    shift = cv.resize(
        rng.standard_normal((7, 7, 2)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    y, x = np.indices((n, n), dtype="f")
    support = cv.remap(
        support, np.dstack([x, y]) + shift * rng.uniform(0, 4), None, cv.INTER_LINEAR
    )
    alpha = cv.GaussianBlur(support, (9, 9), rng.uniform(0.4, 2)) * rng.uniform(0.5, 1)
    mode = rng.integers(4)
    if mode == 0:
        surface = other
    elif mode == 1:
        surface = patch.astype("f") * rng.uniform(0.25, 0.65)
    elif mode == 2:
        surface = patch.astype("f") + rng.uniform(-90, 90, (1, 1, 3))
    else:
        surface = (
            patch.mean((0, 1)) + rng.uniform(-65, 65, 3) + rng.normal(0, 14, (n, n, 1))
        )
    return np.uint8(
        np.clip(patch + (surface.astype("f") - patch) * alpha[..., None], 0, 255)
    ), support


def learn(train, mask, seed, steps=700, *, damage=corrupt):
    rng = np.random.default_rng(seed)
    n = 80
    y, x = np.where(mask)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(5).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = []
            targets = []
            for j, (k, i) in enumerate(
                rng.integers([0, 0], [len(train), len(y)], (16, 2))
            ):
                v = int(np.clip(y[i] - n // 2, 0, mask.shape[0] - n))
                u = int(np.clip(x[i] - n // 2, 0, mask.shape[1] - n))
                patch = train[k, v : v + n, u : u + n]
                target = np.zeros((n, n), "f")
                if j % 3:
                    a, b = rng.integers(0, np.array(mask.shape) - n + 1)
                    patch, target = damage(patch, train[k, a : a + n, b : b + n], rng)
                batch.append(features(patch))
                targets.append(target)
            pred = net(torch.from_numpy(np.stack(batch)))
            truth = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2)
            loss = F.binary_cross_entropy_with_logits(pred, truth)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def field(net, mask, im, *, encode=features):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    sl = np.s_[
        max(0, y - 24) // 4 * 4 : (y + h + 27) // 4 * 4,
        max(0, x - 24) // 4 * 4 : (x + w + 27) // 4 * 4,
    ]
    a = encode(im[sl])
    views = []
    for i in range(4):
        b = np.rot90(a, i).copy()
        views.append(np.rot90(cv.resize(net.raw(b), b.shape[1::-1]), -i))
    out = np.full(mask.shape, -20, "f")
    out[sl] = np.mean(views, 0)
    out[~mask] = -20
    return out


def texture(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    sat = cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1]
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1)

    def blur(a):
        return cv.blur(a, (13, 13))

    detail = blur(abs(gray - cv.blur(gray, (7, 7))))
    alignment = np.hypot(blur(dx), blur(dy)) / (blur(np.hypot(dx, dy)) + 1)
    return np.minimum(detail, 25.5) * (1 - alignment) * blur(sat) / 160


def maps(f, tx):
    return [
        cv.blur(layer, (k, k))
        for layer in (f + 0.3 * tx, f + 0.6 * tx, f, tx)
        for k in (5, 15, 31)
    ]


def evaluate(net, mask, im):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    sl = np.s_[y : y + h, x : x + w]
    f = field(net, mask, im)[sl]
    tx = texture(im[sl])
    return f, maps(f, tx), sl


def peaks(layers):
    return [float(v.max()) for v in layers]


def limits_from(cal):
    if not len(cal) or not np.isfinite(cal).all():
        raise ValueError("Missing normal material calibration")
    return np.max(cal, axis=0)


def outline(layer, pos, threshold):
    _, labels = cv.connectedComponents(np.uint8(layer > threshold))
    j = labels.flat[pos]
    if not j:
        return np.zeros_like(layer, bool)
    return cv.dilate(np.uint8(labels == j), np.ones((7, 7), "B")) > 0


def options(f, layers, limits):
    z = np.array(peaks(layers))
    out = {}
    for name, start, end in [("combined", 0, 6), ("neural", 6, 9), ("texture", 9, 12)]:
        scores = (z[start:end] - limits[start:end]) / np.maximum(
            1, abs(limits[start:end])
        )
        if scores.max() <= 0:
            continue
        pos = layers[start + scores.argmax()].argmax()
        out[name] = outline(layers[1], pos, 0)
        if name == "combined":
            out["tight"] = outline(layers[1], pos, 0.75)
            out["wide"] = outline(f, pos, -2)
    return out


def choose(sizes, prior, native, mode="full"):
    if mode == "before" or (mode == "empty" and prior):
        return None
    key = mode if mode in ("neural", "texture", "tight", "wide") else "combined"
    area = sizes.get(key, 0)
    if not area:
        return None
    if mode == "unguarded":
        return key
    if prior and prior in native and mode != "local":
        return key
    if prior < 80**2 and area > prior:
        return key
    return None


def predict(net, mask, limits, im, prior, native_masks):
    f, layers, sl = evaluate(net, mask, im)
    opts = options(f, layers, limits)
    key = choose(
        {k: int(m.sum()) for k, m in opts.items()},
        int(prior.sum()),
        {int(m.sum()) for m in native_masks},
    )
    if not key:
        return prior
    result = np.zeros_like(prior)
    result[sl] = opts[key]
    return result
