"""Learn obstructions in enclosed regions of a recurring visual pattern."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .mobile_copy import channels
from .motif_damage import locate
from .motif_zoom import outlines


def cavity(template):
    empty = cv.threshold(template, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    padded = np.pad(empty, 1, constant_values=1)
    cv.floodFill(padded, None, (0, 0), 0)
    _, labels, stats, _ = cv.connectedComponentsWithStats(padded[1:-1, 1:-1])
    if len(stats) < 2:
        raise ValueError("No enclosed region")
    return labels == 1 + stats[1:, 4].argmax()


def filled(template, core):
    tile = template.copy()
    tile[core] = np.percentile(template, 85)
    return tile


def match(gray, tile):
    field = cv.matchTemplate(gray, tile, cv.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv.minMaxLoc(field)
    return (x + (len(tile) - 1) / 2, y + (len(tile) - 1) / 2, score)


def observations(im, template, count, core):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    side = len(template)
    points = list(locate(im, template, count)[:-1])
    points.append(match(gray, filled(template, core)))
    small = match(
        gray,
        cv.resize(template, (round(side * 2 / 3),) * 2, interpolation=cv.INTER_AREA),
    )
    crops = np.stack(
        [cv.getRectSubPix(gray, (side, side), tuple(p[:2])) for p in points]
    )
    return np.array(points), crops, small


def example(gray, core, rng):
    n = len(gray)
    shift = rng.uniform(-0.25, 0.25, 2) * n
    matrix = cv.getRotationMatrix2D(
        ((n - 1) / 2,) * 2, rng.uniform(0, 360), rng.uniform(0.5, 1.8)
    )
    matrix[:, 2] += shift
    obj = cv.warpAffine(gray, matrix, (n, n), borderMode=cv.BORDER_REFLECT)
    support = core.copy()
    if rng.random() < 0.65:
        y, x = np.mgrid[:n, :n] - (n - 1) / 2
        angle = rng.uniform(0, np.pi)
        support &= abs(
            x * np.cos(angle) + y * np.sin(angle) + rng.uniform(-4, 4)
        ) < rng.uniform(4, 12)
    alpha = cv.GaussianBlur(np.float32(support), (5, 5), rng.uniform(0.5, 1.2))
    texture = obj.astype("f") * rng.uniform(0.1, 0.8) + rng.uniform(55, 180)
    patch = np.uint8(np.clip(gray + alpha * (texture - gray), 0, 255))
    return patch, np.float32(support)


def learn(crops, core, seed, steps=350):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(3).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0005
            batch = []
            targets = []
            for j, k in enumerate(rng.integers(len(crops), size=20)):
                gray = crops[k]
                target = np.zeros_like(core, "f")
                if j % 2:
                    gray, target = example(gray, core, rng)
                batch.append(channels(gray, core))
                targets.append(target)
            pred = net(torch.from_numpy(np.stack(batch)))
            truth = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2)
            loss = F.binary_cross_entropy_with_logits(pred, truth)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def response(net, core, crops):
    scores = (
        net(torch.from_numpy(np.stack([channels(g, core) for g in crops])))
        .sigmoid()
        .numpy()
    )
    return np.stack([cv.resize(score, core.shape[::-1]) * core for score in scores])


def render(shape, point, mask):
    out = np.zeros(shape, bool)
    x, y = np.rint(point[:2] - (np.array(mask.shape[::-1]) - 1) / 2).astype(int)
    out[y : y + len(mask), x : x + mask.shape[1]] = mask
    return out


def evidence(core, obs):
    pts, crops, small = obs
    inner = cv.distanceTransform(np.uint8(core), cv.DIST_L2, 5) > len(core) / 9
    if not inner.any():
        raise ValueError("Opening too small")
    v = crops[:, inner]
    peaks = v[:-1].max(1)
    j = int(peaks.argmax())
    return j, [
        float(peaks[j]),
        float(v[-1].mean() * pts[-1, 2]),
        float(small[2]),
        float(pts[-2, 2]),
    ]


def calibrate(core, rows):
    values = np.array([evidence(core, z)[1] for z in rows])
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Need normal calibration examples")
    peak, filled_score, small, _ = values.max(0)
    return [
        float(peak),
        float(filled_score),
        float(max(small, np.median(values[:, 3]))),
        float(np.percentile(values[:, 3], 5)),
    ]


def source(stats, limits):
    peak, filled_score, small, weak = stats
    if peak > limits[0]:
        return "opening"
    if filled_score > limits[1] and weak < limits[3]:
        return "filled"
    if small > limits[2]:
        return "small"
    return None


def options(im, template, core, net, zoom, obs, limits):
    j, stats = evidence(core, obs)
    kind = source(stats, limits)
    pts, crops, small = obs
    if kind is None:
        return stats, {}
    if kind == "small":
        x, y, score = small
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        masks = outlines(
            gray,
            template,
            zoom,
            (score, round(len(template) * 2 / 3) / len(template), x, y),
        )
        masks["margin"] = (
            cv.dilate(
                np.uint8(masks["learned"]),
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)),
            )
            > 0
        )
        return stats, masks
    if kind == "filled":
        j = -1
    field = response(net, core, crops)[j]
    inner = cv.distanceTransform(np.uint8(core), cv.DIST_L2, 5)
    masks = {
        "whole": core,
        "inner": inner > 2,
        "learned": field > 0.5,
        "loose": field > 0.1,
        "bright": (crops[j] > limits[0]) & core,
    }
    _, labels = cv.connectedComponents(np.uint8(masks["bright"]))
    seed = masks["bright"] & (inner > len(core) / 9)
    active = masks["bright"] & np.isin(labels, np.unique(labels[seed]))
    side = 2 * round(len(core) / 6) + 1
    masks["partial"] = cv.dilate(np.uint8(active), np.ones((side, side), "B")) > 0
    return stats, {
        key: render(im.shape[:2], pts[j], mask) for key, mask in masks.items()
    }


def choose(stats, limits, size, areas, prior, mode="full"):
    kind = source(stats, limits)
    if mode == "before" or kind is None:
        return None
    if kind == "filled":
        if prior > 2 * size or mode == "empty" and prior:
            return None
    elif prior:
        return None
    if kind == "small":
        if mode == "openings":
            return None
        return {"raw": "learned", "fixed": "wide", "expanded": "expanded"}.get(
            mode, "margin"
        )
    if mode == "small":
        return None
    if mode == "raw":
        return "learned"
    if mode == "fixed":
        return "inner"
    if kind == "opening" and areas["learned"] < size / 10:
        return "partial"
    return "inner"


def predict(im, template, count, net, zoom, limits, prior):
    core = cavity(template)
    obs = observations(im, template, count, core)
    stats, opts = options(im, template, core, net, zoom, obs, limits)
    key = choose(
        stats,
        limits,
        int(core.sum()),
        {k: int(v.sum()) for k, v in opts.items()},
        int(prior.sum()),
    )
    return opts[key] if key and opts[key].any() else prior
