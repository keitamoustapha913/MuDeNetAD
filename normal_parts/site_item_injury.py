"""Learn local tears and texture changes in centered landmark crops."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .blemish import features
from .discontinuity import SurfaceNet

SIDE = 96


def crops(image, points, radius, *, spare=True):
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(
                    image, (2 * radius, 2 * radius), tuple(map(float, p[:2]))
                ),
                (SIDE, SIDE),
                interpolation=cv.INTER_AREA,
            )
            for p in (points[:-1] if spare else points)
        ]
    )


def injury(crop, rng):
    n = len(crop)
    alpha = np.zeros((n, n), "f")
    angle = rng.uniform(0, 2 * np.pi)
    basis = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-basis[1], basis[0]])
    center = n / 2 + rng.uniform(-0.32, 0.32, 2) * n
    length = rng.uniform(6, 25)
    width = rng.uniform(1, min(length, 10))
    pts = center + np.linspace(-length, length, 9)[:, None] * basis
    pts += rng.normal(0, 1.5, (9, 1)) * normal
    for p, w in zip(pts, np.sin(np.linspace(0, np.pi, 9)), strict=True):
        cv.circle(alpha, tuple(np.rint(p).astype(int)), max(1, round(width * w)), 1, -1)
    cv.polylines(alpha, [np.rint(pts).astype("i")], False, 1, max(1, round(width)))
    rim = cv.dilate(alpha, np.ones((5, 5), "B")) - alpha
    strength = rng.uniform(0.25, 0.85)
    change = rng.choice([-1, 1]) * strength * 130
    residual = rng.normal(0, rng.uniform(5, 35), (n, n)).astype("f")
    shift = rng.uniform(-30, 30, 3).astype("f")
    delta = (change + residual)[..., None] + shift
    blur = rng.uniform(0.35, 1.4)
    blend = lambda a: cv.GaussianBlur(a, (9, 9), blur)[..., None]
    out = crop + blend(alpha) * delta - blend(rim) * change * rng.uniform(0, 0.65)
    return np.clip(out, 0, 255).astype("B"), alpha


def fit(bank, seed, steps=600, *, corrupt=injury):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(5).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = []
            targets = []
            for j, i in enumerate(rng.integers(len(bank), size=12)):
                crop = np.rot90(bank[i], rng.integers(4)).copy()
                target = np.zeros(crop.shape[:2], "f")
                if j % 3:
                    crop, target = corrupt(crop, rng)
                batch.append(features(crop))
                targets.append(target)
            z = net(torch.from_numpy(np.stack(batch)))
            y = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2)
            loss = F.binary_cross_entropy_with_logits(z, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, bank):
    x = np.stack([features(crop) for crop in bank])
    views = []
    for i in range(4):
        z = net(torch.from_numpy(np.rot90(x, i, (1, 2)).copy())).numpy()
        views.append(np.rot90(z, -i, (1, 2)))
    return np.mean(views, axis=0)


def strongest(scores, width=3):
    """Compare local evidence inside the central seven eighths of each radius."""
    n = scores.shape[-1]
    y, x = np.indices((n, n)) - (n - 1) / 2
    smooth = np.stack([cv.blur(m, (width, width)) for m in scores])
    smooth[:, x * x + y * y > (7 * n / 16) ** 2] = -np.inf
    index = np.unravel_index(smooth.argmax(), smooth.shape)
    return float(smooth[index]), index


def project(mask, center, radius, shape):
    """Map the center of the output grid to the original subpixel landmark."""
    scale = 2 * radius / len(mask)
    u, v = center[:2] - scale * (len(mask) - 1) / 2
    transform = np.array([[scale, 0, u], [0, scale, v]], "f")
    return cv.warpAffine(mask.astype("f"), transform, shape[::-1]) >= 0.5


METHODS = ("item_surface", "centered_peak", "item_injury")


def evidence(image, points, radius, scores):
    strength, (obj, y, x) = strongest(scores)
    n = scores.shape[-1]
    center = points[obj, :2]
    offset = (np.array([x, y]) - (n - 1) / 2) * (2 * radius / n)
    location = tuple(map(int, np.rint(center + offset)))
    patch = cv.getRectSubPix(image, (61, 61), location)
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY).astype("f")
    roughness = cv.cornerMinEigenVal(gray, 15)[30, 30]
    return strength, roughness, (obj, y, x)


def review(val, test, rows, radius, truth):
    from .blemish import outline

    calibration = np.array([evidence(im, pts, radius, z)[:2] for im, pts, z in val])
    limit = calibration[:, 0].max()
    floor = np.percentile(calibration[:, 1], 25)
    result = {key: list(rows) for key in METHODS}
    for i, (row, sample) in enumerate(zip(rows, test, strict=True)):
        if row[2]:
            continue
        im, pts, z = sample
        score, roughness, (obj, y, x) = evidence(im, pts, radius, z)
        if score <= limit:
            continue
        local = outline(z[obj], y * z.shape[-1] + x, score - 2)
        mask = project(local, pts[obj], radius, im.shape[:2])
        record = (*row[:2], mask.sum(), row[3], (mask & truth(i)).sum())
        result["centered_peak"][i] = record
        if roughness >= floor:
            result["item_injury"][i] = record
    return result


def extend(root, previous, mixtures, *, capture=None):
    from localization_metrics import load_mask

    from .data import load_normals, read
    from .site_crowd import locate

    result = {s: dict.fromkeys(METHODS, v["item_surface"]) for s, v in previous.items()}
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    shape = train.shape[1:3]

    def truth(i):
        p = paths[i]
        if p.parent.name == "good":
            return np.zeros(shape, bool)
        return load_mask(root, p.parent.name, p, shape)

    for seed, mix in mixtures.items():
        crowd = mix.crowd
        points = locate(crowd.detector, train)
        bank = np.concatenate(
            [
                crops(im, pts, crowd.radius)
                for im, pts in zip(train, points, strict=True)
            ]
        )
        net = fit(bank, seed)
        if capture is not None:
            capture[seed] = net

        def samples(images, crowd=crowd, net=net):
            for im in images:
                pts = np.column_stack(crowd.detector.locate(im))
                yield im, pts, fields(net, crops(im, pts, crowd.radius))

        result[seed] = review(
            samples(val),
            samples(map(read, paths)),
            previous[seed]["item_surface"],
            crowd.radius,
            truth,
        )
    return result
