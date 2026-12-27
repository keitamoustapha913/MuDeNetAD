"""Recognize enlarged copies of a learned motif and estimate their visible extent."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet


def scan(gray, template):
    side = len(template) // 2
    tile = cv.resize(template, (side, side), interpolation=cv.INTER_AREA)
    best = None
    for scale in np.arange(1.25, 3.25, 0.125):
        factor = 0.5 / scale
        if min(gray.shape) * factor < side:
            break
        view = cv.resize(gray, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
        field = cv.matchTemplate(view, tile, cv.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv.minMaxLoc(field)
        if best is None or score > best[0]:
            best = (
                score,
                float(scale),
                (x + side / 2) / factor - 0.5,
                (y + side / 2) / factor - 0.5,
            )
    if best is None:
        raise ValueError("Image too small for motif search")
    return best


def prototype(template):
    mask = cv.threshold(template, 0, 1, cv.THRESH_OTSU)[1]
    if not mask.any() or mask.all():
        raise ValueError("Need a contrasting motif")

    def distance(m):
        return cv.distanceTransform(m, cv.DIST_L2, 5)

    return cv.copyMakeBorder(
        distance(mask) - distance(1 - mask), 8, 8, 8, 8, cv.BORDER_REPLICATE
    )


def channels(gray, proto):
    detail = gray.astype("f") - cv.GaussianBlur(gray, (7, 7), 1.5)
    return np.dstack(
        [
            gray,
            np.uint8((128 + detail * 4).clip(0, 255)),
            np.uint8((128 + proto * 12).clip(0, 255)),
        ]
    )


def example(gray, proto, rng):
    n = len(gray)
    # Vary local thickness and centre independently of brightness.
    delta = cv.resize(
        rng.standard_normal((5, 5)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    level = proto + delta * rng.uniform(0, 2) + rng.uniform(-1, 4)
    level = cv.warpAffine(
        level,
        np.float32([[1, 0, rng.uniform(-2, 2)], [0, 1, rng.uniform(-2, 2)]]),
        (n, n),
        borderMode=cv.BORDER_REPLICATE,
    )
    support = np.float32(level > 0)
    texture = cv.resize(
        rng.standard_normal((6, 6)).astype("f"), (n, n), interpolation=cv.INTER_CUBIC
    )
    surface = rng.uniform(65, 235) + texture * rng.uniform(0, 35)
    surface += rng.uniform(0, 110) * np.exp(-(level**2) / 2)
    alpha = cv.GaussianBlur(support, (5, 5), rng.uniform(0.35, 1.1))
    view = np.uint8(np.clip(gray + alpha * (surface - gray), 0, 255))
    return channels(view, proto), support


def train_zoom(train, template, seed, steps=400):
    proto = prototype(template)
    n = len(proto)
    if n % 4 or not len(train):
        raise ValueError("Need normal crops with side divisible by four")
    views = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train]
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(3).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0005
            batch = []
            for _ in range(16):
                im = views[rng.integers(len(views))]
                y, x = rng.integers(0, np.array(im.shape) - n + 1)
                batch.append(example(im[y : y + n, x : x + n], proto, rng))
            inputs, targets = zip(*batch, strict=True)
            logits = net(torch.from_numpy(np.stack(inputs)))
            truth = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2)
            loss = F.binary_cross_entropy_with_logits(logits, truth)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def outlines(gray, template, net, match):
    _, scale, x, y = match
    proto = prototype(template)
    n = len(proto)
    mat = np.float32(
        [[scale, 0, x - (n - 1) * scale / 2], [0, scale, y - (n - 1) * scale / 2]]
    )
    patch = cv.warpAffine(
        gray, mat, (n, n), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    )
    logits = cv.resize(net.raw(channels(patch, proto)), (n, n))
    masks = {
        name: cv.warpAffine(a, mat, gray.shape[::-1], borderValue=-100) > 0
        for name, a in {"fixed": proto, "wide": proto + 1.5, "learned": logits}.items()
    }
    masks["expanded"] = (
        cv.dilate(
            np.uint8(masks["learned"]),
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)),
        )
        > 0
    )
    return masks


def limits_from(cal):
    if not len(cal) or not np.isfinite(cal).all():
        raise ValueError("Need finite normal validation scores")
    return float(np.percentile(cal, 90)), max(cal)


def choose(score, scale, side, prior, limits, mode="full"):
    low, high = limits
    if mode == "before" or not prior:
        return None
    area = (side * scale) ** 2
    if score <= high and (
        mode == "strict" or score <= low or scale < 2 or not area / 3 < prior < 2 * area
    ):
        return None
    return mode if mode in ("fixed", "wide", "learned", "expanded") else "expanded"


def predict(gray, template, net, limits, prior):
    if not prior.any():
        return prior
    match = scan(gray, template)
    key = choose(*match[:2], len(template), int(prior.sum()), limits)
    if key is None:
        return prior
    masks = outlines(gray, template, net, match)
    return masks[key] if masks[key].any() else prior
