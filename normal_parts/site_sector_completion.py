"""Predict the missing portion of a compact part from simulated angular erasures."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from .site_partial_component import candidates
from .site_radial_review import radial

METHODS = (
    "adaptive_band",
    "quiet_only",
    "network_only",
    "joint_sector",
    "soft_sector",
    "profile_review",
    "deformation",
)


def sample(image, points, model):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return np.stack(
        [
            radial(gray, x, y, 3 * model.population.radius)
            for _, x, y in points[: model.population.count]
        ]
    )


def fit(x, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        bank = torch.from_numpy(x).flatten(0, 1) / 255
        net = nn.Sequential(
            nn.Conv1d(28, 32, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 16, 5, padding=6, dilation=3, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(300):
            z = bank[torch.randint(len(bank), (32,))]
            a = (torch.arange(128) - torch.randint(128, (32, 1)) + 64) % 128 - 64
            alpha = (torch.randint(4, 40, (32, 1)) - a.abs()).float()
            gap = (alpha / (0.35 + torch.rand(32, 1) * 1.5)).sigmoid() * (
                torch.rand(32, 1) > 0.25
            )
            base = z[:, :6].mean(1, keepdim=True)
            fill = (
                base
                + torch.randn(32, 1, 1) * 0.025
                + torch.randn(32, 1, 1) * torch.linspace(0, 0.05, 28)[None, :, None]
                + torch.randn_like(z) * 0.006
            )
            edit = z + (fill - z) * gap[:, None]
            logits = net(edit - base)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, gap)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def score(net, x):
    t = torch.from_numpy(x).flatten(0, 1) / 255
    return (
        torch.cat([net(z - z[:, :6].mean(1, keepdim=True))[:, 0] for z in t.split(128)])
        .sigmoid()
        .numpy()
        .reshape(*x.shape[:2], 128)
    )


def longest(values):
    """Count adjacent quiet directions even across the angular seam."""
    z = np.concatenate([values, values], -1)
    idx = np.arange(1, z.shape[-1] + 1)
    last = np.maximum.accumulate((~z) * idx, axis=-1)
    return np.minimum(values.shape[-1], (idx - last).max(-1))


def contrast(x):
    return x[..., 10:24, :].std(-2)


def normalized(x):
    profile = x.mean(-1)
    return (profile - profile.mean(-1, keepdims=True)) / profile.std(
        -1, keepdims=True
    ).clip(1)


def inward(x):
    delta = x[..., 8:12, :].mean(-2) - x[..., :6, :].mean(-2)
    return sum(np.roll(delta, k, -1) for k in range(-4, 5)) / 9


def learn(train, val, rows, seed, *, surplus_quantile=0.95):
    profile = np.median(train, (0, 1, 3))
    base = profile[:6].mean()
    bright = np.flatnonzero(profile > base + 0.25 * (profile.max() - base))
    if len(bright) < 2 or bright[0] == 0 or bright[-1] == len(profile) - 1:
        return None
    tree = cKDTree(normalized(train).reshape(-1, 28))
    extent = np.flatnonzero(profile > base + 0.1 * (profile.max() - base))
    net = fit(train, seed)
    quiet = np.median(contrast(train)) * 0.1
    minimum = max(8, int(longest(contrast(val) < quiet).max()) + 1)
    cutoff = np.quantile(rows[:, train.shape[1], 0], surplus_quantile)
    return (
        net,
        quiet,
        minimum,
        cutoff,
        score(net, val).sum(2).max(),
        (bright[0], bright[-1]),
        (
            tree,
            tree.query(normalized(val))[0].max(),
            (extent[0], extent[-1]),
            inward(val).max(),
        ),
    )


def sector(shape, point, missing, bounds, radius):
    x, y = point
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    dist = np.hypot(xx - x, yy - y) * 27 / radius
    angle = np.rint(np.arctan2(yy - y, xx - x) * len(missing) / (2 * np.pi)).astype(
        int
    ) % len(missing)
    return (dist >= bounds[0]) & (dist <= bounds[1]) & missing[angle]


def displaced(x):
    """Trace angular movement of the bright material relative to its usual radius."""
    weights = (x - x[:6].mean(0)).clip(0)
    center = (weights * np.arange(len(x))[:, None]).sum(0) / weights.sum(0).clip(1)
    deviation = abs(center - np.median(center))
    moved = deviation > 3 * np.median(deviation)
    return np.logical_or.reduce([np.roll(moved, k) for k in range(-4, 5)])


def predict(shape, points, x, prob, limits, radius, *, previous_area=0):
    _, quiet, minimum, cutoff, alarm, bounds, profile = limits
    valid = points[: len(x), 0] > cutoff
    smooth = contrast(x) < quiet
    gaps = longest(smooth)
    mass = prob.sum(1)
    result = {}
    for key, eligible in (
        ("quiet_only", valid & (gaps >= minimum)),
        ("network_only", valid & (mass > alarm)),
        ("joint_sector", valid & (mass > alarm) & (gaps >= minimum)),
    ):
        if not eligible.any():
            continue
        merit = gaps if key == "quiet_only" else mass
        j = np.where(eligible, merit, -1).argmax()
        mask = smooth[j] if key == "quiet_only" else prob[j] > 0.5
        result[key] = sector(shape, points[j, 1:], mask, bounds, radius)
        if key == "joint_sector":
            result["soft_sector"] = sector(
                shape, points[j, 1:], prob[j] > 0.2, bounds, radius
            )
            tree, limit, extent, _ = profile
            gap = result["soft_sector"]
            result["profile_review"] = gap
            unusual = tree.query(normalized(x[j]))[0] > limit
            if unusual or previous_area > gap.sum():
                whole = sector(shape, points[j, 1:], np.ones_like(mask), extent, radius)
                # The geometric mean selects the closer area on a log scale.
                if unusual or previous_area > np.sqrt(float(gap.sum()) * whole.sum()):
                    result["profile_review"] = whole
            result["deformation"] = result["profile_review"]
    inner = inward(x)
    strong = valid[:, None] & (inner > profile[-1]) & (prob > 0.5)
    if strong.any():
        j = np.where(strong, inner, -np.inf).max(1).argmax()
        moved = displaced(x[j])
        if (moved & strong[j]).any():
            annulus = sector(shape, points[j, 1:], moved, profile[2], radius)
            intrusion = sector(
                shape, points[j, 1:], prob[j] > 0.2, (8, bounds[0]), radius
            )
            result["deformation"] = annulus | intrusion
    return result


def extend(root, previous, inventory, captures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["adaptive_band"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for s, (_, _, _, points) in captures.items():
        model = inventory[s][0]
        if model.population.count >= points.shape[1]:
            continue

        def collect(images, model=model):
            rows = candidates(model, images)[0]
            return np.stack(
                [sample(im, p, model) for im, p in zip(images, rows, strict=True)]
            ), rows

        x, rows = collect(train)
        limits = learn(x, collect(val)[0], rows, s)
        if limits is None:
            continue
        radius = 3 * model.population.radius
        for i, (path, row, p) in enumerate(
            zip(paths, result[s]["adaptive_band"], points, strict=True)
        ):
            if row[2] > len(model.pattern) ** 2:
                continue
            image = read(path)
            views = sample(image, p, model)
            changes = predict(
                image.shape[:2],
                p,
                views,
                score(limits[0], views[None])[0],
                limits,
                radius,
            )
            if not changes:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in changes.items():
                if mask.any():
                    result[s][key][i] = (
                        *row[:2],
                        mask.sum(),
                        row[3],
                        (mask & target).sum(),
                    )
    return result
