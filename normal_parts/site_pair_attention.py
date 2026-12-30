"""Learn which colors between two recurring regions predict their dimensions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_cell_conservation import codes


def palette(group, images):
    x = codes(images)
    positive = []
    for im in images:
        _, labels, ids = group.regions(im)
        positive.append(np.isin(labels, ids))
    total = np.bincount(x.ravel(), minlength=512)
    return np.bincount(x[np.stack(positive)], minlength=512) / (total + 10)


def objects(image, p):
    mask = np.uint8(p[image] > 0.7)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    _, _, stats, centers = cv.connectedComponentsWithStats(mask)
    ids = np.argsort(-stats[1:, -1])[:3] + 1
    result = np.zeros((3, 7))
    result[: len(ids)] = np.column_stack([stats[ids], centers[ids]])
    return result


def geometry(rows):
    areas = rows[:, :, 4]
    lower, upper = areas[:, 1].min(), areas[:, 2].max()
    if lower <= upper:
        return None
    diff = rows[:, 0, 5:] - rows[:, 1, 5:]
    axis = np.argmax(np.mean(abs(diff), 0))
    if np.min(abs(diff[:, axis])) <= np.max(abs(diff[:, 1 - axis])):
        return None
    return (lower + upper) / 2, int(axis)


def sample(image, row):
    """Normalize distance using the two centers. Preserve transverse coordinates."""
    a, b = sorted(row[:2], key=lambda r: r[5])
    mid = (a[5:] + b[5:]) / 2
    delta = b[5:] - a[5:]
    y, x = np.mgrid[-80:81, -32:33]
    grid = mid + delta * x[..., None] / 100
    grid[..., 1] += y
    return cv.remap(
        image.astype("f"), grid.astype("f"), None, cv.INTER_NEAREST, borderValue=512
    ).astype("i")


def histograms(crops):
    return (
        np.stack([np.bincount(im.ravel(), minlength=513)[:512] for im in crops]).astype(
            "f"
        )
        / crops.shape[2]
    )


def learn(hist, heights, seed, steps=400):
    x = torch.tensor(hist)
    y = torch.tensor(heights, dtype=torch.float32)
    center = y.mean()
    scale = y.std().clamp_min(1)
    target = (y - center) / scale
    colors = (
        torch.tensor(np.indices((8, 8, 8)).reshape(3, -1).T, dtype=torch.float32) / 3.5
        - 1
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            attention, value = net(colors).T
            weights = attention.softmax(0)
            mass = x @ weights
            pred = (x @ (weights * value)) / (mass + 1e-6)
            loss = (pred - target).square().mean() + 0.1 * mass.var() / (
                mass.mean().square() + 1e-6
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            attention, value = net(colors).T
            return attention.softmax(0).numpy(), (value * scale + center).numpy()


def measure(hist, model):
    weights, value = model
    mass = hist @ weights
    return mass, (hist @ (weights * value)) / (mass + 1e-6)


def contrast(crops):
    core = histograms(crops[:, 30:-30]).mean(0)
    outer = histograms(crops[:, np.r_[:30, -30:0]]).mean(0)
    # Equalize the number of sampled pixels after ignoring out-of-frame padding.
    if outer.sum() == 0:
        return np.zeros_like(core, dtype=bool)
    return core > 3 * (outer + 0.001) * (core.sum() / outer.sum())


def offsets(crops, keep):
    masks = np.r_[keep, False][crops]
    y = np.arange(-80, 81)
    return np.stack(
        [
            (m.sum(2) @ y) / m.sum((1, 2)).clip(1)
            for m in (masks[:, :, :10], masks[:, :, -10:])
        ],
        axis=1,
    )


def canonical(rows, axis):
    if axis:
        rows = rows[:, :, [1, 0, 3, 2, 4, 6, 5]]
    return np.stack([r[np.r_[r[:2, 5].argsort(), 2]] for r in rows])


def outline(
    shape,
    row,
    minimum,
    span,
    amount,
    typical,
    delta,
    limit,
    predictions,
    tolerances,
    sites,
    keep,
    image,
):
    a, b = row[:2]
    base = np.zeros(shape, "B")

    def rect(out, x, y, w, h):
        cv.rectangle(
            out,
            (round(x - w / 2), round(y - h / 2)),
            (round(x + w / 2), round(y + h / 2)),
            1,
            -1,
        )

    def gap(out):
        poly = []
        for r, sign in [(a, 1), (b, -1)]:
            x = r[5] + sign * r[2] / 2
            poly.extend([(x, r[6] + sign * j * r[3] / 2) for j in (-1, 1)])
        cv.fillConvexPoly(out, np.rint(poly).astype("i"), 1)

    present = row[:2, 4] >= minimum
    count = len(predictions) + 2
    distance = b[5] - a[5]
    if not present.any() or (present.all() and distance < 0.5 * span):
        return [np.ones(shape, bool)] * count
    if not present.all():
        found = row[:2][present][0]
        side = np.linalg.norm(sites - found[5:], axis=1).argmin()
        rect(base, *sites[1 - side], found[2], found[3])
    elif amount < 0.5 * typical:
        gap(base)
    elif amount > 1.5 * typical:
        x = np.arange(shape[1])
        base[:] = keep[image] & (x > a[5] + a[2] / 2) & (x < b[5] - b[2] / 2)
    elif abs(a[3] - b[3]) > limit[0]:
        for r in (a, b):
            for sign in (-1, 1):
                rect(
                    base,
                    r[5],
                    r[6] + sign * (a[3] + b[3]) / 4,
                    r[2],
                    abs(a[3] - b[3]) / 2,
                )
    outputs = [base.astype(bool)]
    if not base.any() and delta > limit[1]:
        gap(base)
    outputs.append(base.astype(bool))
    for pred, tol in zip(predictions, tolerances, strict=True):
        out = base.copy()
        if not out.any():
            for r in (a, b):
                if abs(pred - r[3]) > tol:
                    for sign in (-1, 1):
                        rect(
                            out,
                            r[5],
                            r[6] + sign * (pred + r[3]) / 4,
                            r[2],
                            abs(pred - r[3]) / 2,
                        )
        outputs.append(out.astype(bool))
    return outputs


def evaluate(
    images,
    group,
    *,
    surfaces=False,
    paired_offsets=False,
    link_proposals=None,
    paired_margins=False,
    loose_ends=False,
):
    if group.count != 2:
        return None
    train, _, test = images
    p = palette(group, train[::3])
    colors = [codes(x) for x in images]
    rows = [np.stack([objects(im, p) for im in ims]) for ims in colors]
    geom = geometry(rows[0])
    if geom is None:
        return None
    minimum, axis = geom
    if (rows[1][:, 1, 4] < minimum).any() or (rows[1][:, 2, 4] >= minimum).any():
        return None
    if axis:
        colors = [x.transpose(0, 2, 1) for x in colors]
    rows = [canonical(r, axis) for r in rows]
    crops = [
        np.stack([sample(im, r) for im, r in zip(x, z, strict=True)])
        for x, z in zip(colors, rows, strict=True)
    ]
    keep = contrast(crops[0])
    hist = [histograms(c) * keep for c in crops]
    typical = np.median(hist[0].sum(1))
    if typical <= 0 or np.max(abs(hist[1].sum(1) / typical - 1)) >= 0.5:
        return None
    heights = [r[:, :2, 3] for r in rows]
    models = [learn(hist[0], heights[0].mean(1), s) for s in (42, 7)]
    predicted = np.stack([measure(hist[2], m)[1] for m in models], 1)
    tol = [
        max(
            np.max(abs(measure(x, m)[1][:, None] - h))
            for x, h in zip(hist[:2], heights[:2], strict=True)
        )
        for m in models
    ]
    # Match the neural predictor against a direct lookup of similar colors.
    from scipy.spatial import cKDTree

    tree = cKDTree(hist[0])
    neighbors = [heights[0][tree.query(x, k=5)[1]].mean((1, 2)) for x in hist]
    tol.append(
        max(
            np.max(abs(n[:, None] - h))
            for n, h in zip(neighbors[:2], heights[:2], strict=True)
        )
    )
    predicted = np.column_stack([predicted, neighbors[2]])
    delta = [abs(np.diff(offsets(c, keep), axis=1)).ravel() for c in crops]
    limit = (
        max(abs(np.diff(h, axis=1)).max() for h in heights[:2]),
        max(d.max() for d in delta[:2]),
    )
    sites = np.median(rows[0][:, :2, 5:], 0)
    span = sites[1, 0] - sites[0, 0]

    changes = {}
    if surfaces:
        from .site_paired_surfaces import review

        changes = review(images, axis)

    attachments = {}
    if paired_offsets:
        from . import site_pair_offsets

        attachments = site_pair_offsets.review(colors, rows, p, keep, typical)

    if link_proposals is not None:
        from . import site_link_continuity

        link_proposals.update(
            site_link_continuity.review(images, rows, axis, keep, colors[0].shape[2])
        )

    margins = {}
    if paired_margins:
        from . import site_pair_margins

        margins = site_pair_margins.review(images, axis, loose_ends=loose_ends)

    def masks():
        for i, (im, r, x, d, pred) in enumerate(
            zip(colors[2], rows[2], hist[2], delta[2], predicted, strict=True)
        ):
            result = outline(
                im.shape,
                r,
                minimum,
                span,
                x.sum(),
                typical,
                d,
                limit,
                pred,
                tol,
                sites,
                keep,
                im,
            )
            if i in changes:
                yield [changes[i]] * len(result)
                continue
            for column in (2, 3):
                if (i, column) in attachments and not result[column].any():
                    result[column] = attachments[i, column]
            yield [
                margins[i, column]
                if (i, column) in margins and m.any()
                else cv.resize(
                    np.uint8(m.T if axis else m),
                    test.shape[1:3][::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
                for column, m in enumerate(result)
            ]

    return (minimum, span, typical, limit, tol), masks()
