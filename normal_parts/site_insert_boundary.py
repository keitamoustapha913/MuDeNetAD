"""Refine unexplained objects by learning to segment simulated insertions."""

import cv2 as cv
import numpy as np
import torch

from . import site_joint_residue as residue
from .site_color_review import area_budget
from .site_partial_component import candidates
from .site_radial_review import radial

METHODS = ("deformation", "appearance", "insertion", "joint_boundary")


def inserts(images, rows, model, seed, n=384):
    rng = np.random.default_rng(seed)
    size = 128
    r = model.population.radius * 3
    profile = radial(
        model.pattern,
        len(model.pattern) // 2,
        len(model.pattern) // 2,
        len(model.pattern) // 2,
    ).mean(1)
    bright = np.flatnonzero(profile > profile[:6].mean() + 0.25 * np.ptp(profile))
    if not len(bright) or min(images.shape[1:3]) <= size:
        return None
    outer = bright[-1] * r / 27
    pairs = []
    for _ in range(n):
        bg = images[rng.integers(len(images))]
        h, w = bg.shape[:2]
        center = rng.integers([size // 2, size // 2], [w - size // 2, h - size // 2])
        x = cv.getRectSubPix(bg, (size, size), tuple(map(float, center))).astype("f")
        y = np.zeros((size, size), "B")
        a = rng.uniform(-np.pi, np.pi)
        count = rng.integers(1, 3)
        for k in range(count):
            i = rng.integers(len(images))
            p = rows[i, rng.integers(model.population.count), 1:]
            scale = rng.uniform(0.65, 1.3, 2)
            dest = (
                size / 2
                + rng.uniform(-7, 7, 2)
                + (2 * k - count + 1) * outer * 0.9 * np.array([np.cos(a), np.sin(a)])
            )
            mat = cv.getRotationMatrix2D((0, 0), rng.uniform(0, 360), 1)
            mat[:, :2] *= scale
            mat[:, 2] = dest - mat[:, :2] @ p
            patch = cv.warpAffine(images[i], mat, (size, size)).astype("f")
            mask = np.zeros_like(y)
            angle = np.arange(8) * np.pi / 4
            polygon = (
                np.stack([np.cos(angle), np.sin(angle)], 1)
                * rng.uniform(0.85, 1.15, (8, 1))
                * outer
            )
            cv.fillConvexPoly(
                mask, np.rint(polygon @ mat[:, :2].T + dest).astype("i"), 1
            )
            blend = cv.GaussianBlur(mask.astype("f"), (0, 0), rng.uniform(0.6, 2.2))[
                :, :, None
            ]
            x += (patch * rng.uniform(0.5, 1.1) + rng.uniform(-10, 25) - x) * blend
            y |= mask
        pairs.append((residue.texture(x.clip(0, 255).astype("B")), y[::2, ::2]))
    return [torch.from_numpy(np.stack(arr)).float() for arr in zip(*pairs)]


def fit(images, rows, model, seed, steps=250):
    nn = torch.nn
    data = inserts(images, rows, model, seed)
    if data is None:
        return None
    x, y = data
    mu = x.mean((0, 1, 2))
    std = x.std((0, 1, 2)).clip(1e-4)
    x = ((x - mu) / std).permute(0, 3, 1, 2).contiguous()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        c = 9
        for d in [1, 2, 4, 2, 1]:
            layers.extend([nn.Conv2d(c, 12, 3, padding=d, dilation=d), nn.SiLU()])
            c = 12
        net = nn.Sequential(*layers, nn.Conv2d(c, 1, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            ix = torch.randint(len(y), (8,))
            logits = net(x[ix])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, std


@torch.no_grad()
def field(trained, im):
    net, mu, std = trained
    x = torch.from_numpy(residue.texture(im))
    return net(((x - mu) / std).permute(2, 0, 1)[None])[0, 0].sigmoid().numpy()


def refine(active, prior):
    """Keep the region with the largest intersection with the incoming object."""
    n, labels = cv.connectedComponents(active.astype("B"))
    if n == 1:
        return None
    counts = np.bincount(labels[prior], minlength=n)
    j = 1 + counts[1:].argmax()
    if counts[j] == 0:
        return None
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    closed = cv.morphologyEx((labels == j).astype("B"), cv.MORPH_CLOSE, kernel)
    return cv.morphologyEx(closed, cv.MORPH_OPEN, kernel) > 0


@torch.no_grad()
def predict(image, points, model, span, net, roi, trained, area):
    _, ends, masks, compact = residue.span_masks(span, image, points, model)
    occupied = residue.independent(ends, masks, compact, span.limits[0])
    x = residue.texture(image)
    size, prior = residue.residual(net, x, roi, occupied)
    if not size or size * 4 != area:
        return {}
    classifier, mu, std = net
    texture = classifier((torch.from_numpy(x) - mu) / std).squeeze(-1).sigmoid().numpy()
    insertion = field(trained, image)
    available = roi & (residue.distance(occupied) > 8)
    result = {}
    for key, active in (
        ("appearance", texture > 0.5),
        ("insertion", insertion > 0.1),
        ("joint_boundary", insertion * texture > 0.025),
    ):
        mask = refine(active & available, prior)
        if mask is not None and mask.any():
            result[key] = (
                cv.resize(
                    mask.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
    return result


def extend(root, previous, inventory, captures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["deformation"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    for s, (net, roi, _, points) in captures.items():
        model, span = inventory[s]
        trained = fit(train, candidates(model, train)[0], model, s)
        if trained is None:
            continue
        budget = area_budget(span)
        for i, (path, row, p) in enumerate(
            zip(paths, result[s]["deformation"], points, strict=True)
        ):
            if not 0 < row[2] <= budget or row[2] % 4:
                continue
            image = read(path)
            changes = predict(image, p, model, span, net, roi, trained, row[2])
            if not changes:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in changes.items():
                result[s][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
