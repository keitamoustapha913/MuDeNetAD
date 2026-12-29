"""Find a displaced member of an otherwise familiar set of landmarks."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from .site_crowd import locate

METHODS = ("refined", "fixed", "learned", "geometric")


def residuals(layouts, query):
    """Match without depending on the order in which the detector found parts."""
    cost = ((query[None, :, None, :] - layouts[:, None, :, :]) ** 2).sum(-1)
    errors = np.stack([c[linear_sum_assignment(c)] for c in cost])
    total = errors.sum(1)
    best = total.argsort()[:5]
    # Compare joint matches with independent placement and the layouts that
    # best explain the rest of the set when one member is ignored.
    joint = np.sqrt(errors[best].mean(0))
    isolated = np.sqrt(np.sort(cost.min(2), axis=0)[:5].mean(0))
    others = (total[:, None] - errors).argsort(0)[:5]
    conditional = np.sqrt(np.take_along_axis(errors, others, axis=0).mean(0))
    return np.sqrt(total[best]).mean(), np.stack([joint, isolated, conditional], axis=1)


def simulations(layouts, radius, seed, *, validation=None):
    rng = np.random.default_rng(seed)
    features = []
    labels = []
    source = layouts if validation is None else validation
    for i, layout in enumerate(source):
        changed = layout.copy()
        j = rng.integers(len(layout))
        angle = rng.uniform(-np.pi, np.pi)
        changed[j] += (
            np.array([np.sin(angle), np.cos(angle)]) * radius * rng.uniform(0.25, 1)
        )
        bank = np.delete(layouts, i, axis=0) if validation is None else layouts
        _, errors = residuals(bank, changed)
        features.append(errors / radius)
        labels.append(j)
    return torch.tensor(np.stack(features), dtype=torch.float32), torch.tensor(labels)


def fit(layouts, radius, seed):
    x, y = simulations(layouts, radius, seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.04)
        for _ in range(120):
            scores = net(x).squeeze(-1)
            loss = nn.functional.cross_entropy(scores, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


def boundary(image, point, radius):
    """Refine the detected center and size by comparing both sides of the rim."""
    offsets = np.linspace(-0.5, 0.5, 23) * radius
    dy, dx, r = np.meshgrid(
        offsets, offsets, np.linspace(0.7, 1.8, 24) * radius, indexing="ij"
    )
    circles = np.stack([dx, dy, r], -1).reshape(-1, 3) + [*point, 0]
    theta = np.arange(128) * np.pi / 64
    directions = np.stack([np.cos(theta), np.sin(theta)], 1)
    coords = circles[:, None, :2] + circles[:, None, 2:] * directions
    smooth = cv.GaussianBlur(image.astype("f"), (5, 5), 1.2)
    a, b = [
        cv.remap(
            smooth,
            (coords + sign * 3 * directions).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        for sign in (-1, 1)
    ]
    score = np.linalg.norm(a - b, axis=2).mean(1)
    return circles[score.argmax()]


def disk(shape, circle):
    out = np.zeros(shape, "B")
    x, y, r = np.rint(circle).astype(int)
    cv.circle(out, (x, y), r, 1, -1)
    return out.astype(bool)


def valid(points, pool, k):
    active = points[points[:, 2] > pool.limit, :2]
    if len(active) != k:
        return None
    x, y = active.astype(int).T
    return active if pool.part[y, x].all() else None


@torch.no_grad()
def proposals(image, query, layouts, limit, radius, model):
    distance, errors = residuals(layouts, query)
    if distance <= limit:
        return {}
    index = errors[:, 0].argmax()
    selected = int(model(torch.tensor(errors / radius, dtype=torch.float32)).argmax())
    shape = image.shape[:2]
    fitted = disk(shape, boundary(image, query[index], radius))
    return {
        "fixed": disk(shape, [*query[index], radius]),
        "geometric": fitted,
        "learned": fitted
        if index == selected
        else disk(shape, boundary(image, query[selected], radius)),
    }


def review(mix, val, images, points, seed, previous, truth):
    result = {name: list(previous) for name in METHODS}
    pool = mix.crowd
    reference = mix.layouts[:, :, ::-1]
    k = reference.shape[1]
    x, y = reference.astype(int).transpose(2, 0, 1)
    layouts = reference[pool.part[y, x].all(1)]
    normal = [q for row in val if (q := valid(row, pool, k)) is not None]
    if len(layouts) < 6 or not normal:
        return result
    limit = max(residuals(layouts, q)[0] for q in normal)
    model = fit(layouts, pool.radius, seed)
    features, labels = simulations(layouts, pool.radius, 123, validation=normal)
    simple = features[:, :, 0].argmax(1)
    learned = model(features).squeeze(-1).argmax(1)
    print(
        seed,
        "layout validation",
        len(normal),
        limit,
        int((simple == labels).sum()),
        int((learned == labels).sum()),
        flush=True,
    )
    for i, (image, row, p, target) in enumerate(
        zip(images, previous, points, truth, strict=True)
    ):
        if row[2] != pool.part.sum():
            continue
        query = valid(p, pool, k)
        if query is None:
            continue
        for key, mask in proposals(
            image, query, layouts, limit, pool.radius, model
        ).items():
            result[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result


def extend(root, previous, mixtures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {s: dict.fromkeys(METHODS, v["refined"]) for s, v in previous.items()}
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    val = load_normals(root / "validation/good")
    images = np.stack([read(p) for p in paths])
    shape = images.shape[1:3]
    truth = [
        np.zeros(shape, bool)
        if p.parent.name == "good"
        else load_mask(root, p.parent.name, p, shape)
        for p in paths
    ]
    for s, mix in mixtures.items():
        detector = mix.crowd.detector
        result[s] = review(
            mix,
            locate(detector, val),
            images,
            locate(detector, images),
            s,
            previous[s]["refined"],
            truth,
        )
    return result
