"""Learn when the exterior is visible inside a normally continuous surface."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_enclosure as geometry
from .site_ragged_edge import RaggedEdge

METHODS = (
    "reinspect",
    "brightness",
    "rectangle",
    "fitted",
    "expanded",
    "brightness_rough",
    "rough",
)


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return np.dstack((image, gray, cv.blur(gray, (3, 3)), cv.blur(gray, (5, 5))))


def coordinates(shape, frame):
    origin, axes, _ = frame
    y, x = np.indices(shape, dtype="f")
    return [a * (x - origin[0]) + b * (y - origin[1]) for a, b in axes]


def depth(shape, frame):
    u, v = coordinates(shape, frame)
    w, h = frame[2]
    return np.minimum.reduce([u, v, w - u, h - v])


def samples(images):
    rng = np.random.default_rng(42)
    rows = []
    for image in images[::6]:
        frame = geometry.frame(image)
        if frame is None or min(frame[2]) < 80:
            return None
        d = depth(image.shape[:2], frame)
        x = features(image)
        g = x[:, :, 3]
        if not (d > 15).any() or not (d < -10).any():
            return None
        dark = np.percentile(g[d > 15], 1)
        for mask, label in [(d < -10, 1), (d > 15, 0), ((d > 15) & (g <= dark), 0)]:
            indices = rng.choice(np.flatnonzero(mask), 128)
            rows.append(
                np.column_stack([x.reshape(-1, 6)[indices], np.full(128, label)])
            )
    if not rows:
        return None
    data = np.vstack(rows)
    upper = np.percentile(data[data[:, -1] == 1, 3], 99)
    lower = np.percentile(data[data[:, -1] == 0, 3], 1)
    if upper >= lower:
        return None
    return data, float(upper)


def fit(rows, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        x = torch.tensor(rows[:, :-1], dtype=torch.float32) / 16 - 1
        y = torch.tensor(rows[:, -1:], dtype=torch.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=0.04)
        for _ in range(120):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def field(x, net, upper):
    mask = x[:, :, 3] <= 2 * upper
    out = np.full(mask.shape, -100, "f")
    out[mask] = net(torch.from_numpy(x[mask]).float() / 16 - 1).numpy().ravel()
    return out


def fitted_depth(frame, z):
    """Refit each side independently, discounting gaps in the outline."""
    origin, axes, size = frame
    u, v = coordinates(z.shape, frame)
    result = []
    exterior = (z > 0).astype("f")
    for dim, (a, b) in enumerate([(u, v), (v, u)]):
        w, h = size[dim], size[1 - dim]
        for flip in [False, True]:
            j = np.arange(round(h))
            i = np.arange(-10, 40)
            coords = np.stack(np.meshgrid(w - i if flip else i, j), 2).astype("f")
            if dim:
                coords = coords[:, :, ::-1]
            grid = origin + coords @ axes
            strip = cv.remap(exterior, grid, None, cv.INTER_LINEAR)
            material = cv.blur(strip, (3, 3)) < 0.5
            line = i[material.argmax(1)]
            inside = (j > 20) & (j < h - 20) & material.any(1)
            # Deep cuts can pull least squares past every intact point.
            slope = 0.0
            intercept = np.median(line[inside]) if inside.any() else 0.0
            for _ in range(3):
                ok = inside & (np.abs(line - j * slope - intercept) < 5)
                if ok.sum() > 10:
                    slope, intercept = np.polyfit(j[ok], line[ok], 1)
            result.append((w - a if flip else a) - slope * b - intercept)
    return np.minimum.reduce(result)


def close(mask, k):
    return cv.morphologyEx(mask.astype("B"), cv.MORPH_CLOSE, np.ones((k, k), "B"))


def peak(d, z):
    n, labels, st, _ = cv.connectedComponentsWithStats(close((z > 2) & (d >= 8), 5))
    if n == 1:
        return 0, None
    j = 1 + np.argmax(st[1:, 4])
    return int(st[j, 4]), labels == j


def outline(d, z, seed):
    _, labels = cv.connectedComponents(close((z > 0) & (d >= 0), 9))
    return np.isin(labels, np.unique(labels[seed])) & (labels > 0)


def candidates(image, net, upper):
    frame = geometry.frame(image)
    if frame is None or min(frame[2]) < 80:
        return
    x = features(image)
    z = field(x, net, upper)
    raw = np.where(x[:, :, 3] <= upper, 3.0, -3.0)
    for key, d, scores in [
        ("brightness", fitted_depth(frame, raw), raw),
        ("rectangle", depth(z.shape, frame), z),
        ("fitted", fitted_depth(frame, z), z),
    ]:
        area, seed = peak(d, scores)
        yield key, area, seed, d, scores


def calibrate(train, val, net, upper):
    limits = dict.fromkeys(METHODS[1:4], 0)
    for group in (train[::6], val):
        for image in group:
            for key, area, *_ in candidates(image, net, upper):
                limits[key] = max(area, limits[key])
    return limits


def predict(image, prior, net, upper, limits, ragged):
    result = {}
    for key, area, seed, d, z in candidates(image, net, upper):
        if area <= limits[key] or prior > 4 * area:
            continue
        region = outline(d, z, seed)
        result[key] = region
        if key in ("brightness", "fitted"):
            grown = cv.dilate(region.astype("B"), np.ones((5, 5), "B")) > 0
            if key == "fitted":
                result["expanded"] = grown
            name = "rough" if key == "fitted" else "brightness_rough"
            result[name] = ragged.predict(image, grown, 25)
    return result


def extend(root, previous, *, capture=None):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["reinspect"]) for key in METHODS}
        for s, rows in previous.items()
    }
    train = load_normals(root / "train/good")
    sample = samples(train)
    if sample is None:
        return result
    rows, upper = sample
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    for seed, records in result.items():
        net = fit(rows, seed)
        limits = calibrate(train, val, net, upper)
        print(root.name, seed, "opening limits", limits, flush=True)
        ragged = RaggedEdge.learn(train, seed)
        if ragged is None:
            continue
        if capture is not None:
            capture[seed] = net, upper, limits, ragged
        for i, (path, row) in enumerate(zip(paths, records["reinspect"], strict=True)):
            image = read(path)
            masks = predict(image, row[2], net, upper, limits, ragged)
            if not masks:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in masks.items():
                records[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result
