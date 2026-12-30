"""Learn visible component areas from automatically generated masks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_set_completion as sets


def channels(im):
    sm = sets.planes(im)[0]
    gray = cv.cvtColor(sm, cv.COLOR_BGR2GRAY).astype("f") / 128
    return np.stack(
        [
            gray,
            gray - cv.blur(gray, (11, 11)),
            cv.resize(
                abs(cv.Laplacian(cv.cvtColor(im, cv.COLOR_BGR2GRAY), 5)),
                (256, 192),
                interpolation=cv.INTER_AREA,
            )
            / 60,
        ]
    )


def target_map(im, pairs, pts, types, r):
    y = np.zeros((192, 256), "B")
    for a, b in np.rint(pairs * [256 / im.shape[1], 192 / im.shape[0]]).astype(int):
        cv.line(y, tuple(a), tuple(b), 3, r)
    for p, t in zip(pts, types, strict=True):
        cv.circle(y, tuple(p[:2].astype(int)), r, 1 + int(t[0]), -1)
    return y


@torch.random.fork_rng(devices=[])
def fit(x, y, s, steps=700):
    torch.manual_seed(s)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 1, 1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, 1, 2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, 1, 1),
        nn.SiLU(),
        nn.Conv2d(16, 4, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for step in range(steps):
        ids = torch.randint(len(x), (5,))
        a = x[ids]
        b = y[ids]
        if step % 2:
            a, b = a.flip(-1), b.flip(-1)
        if step % 4 < 2:
            a, b = a.flip(-2), b.flip(-2)
        out = net(a.contiguous(memory_format=torch.channels_last))
        loss = nn.functional.cross_entropy(
            out, b[:, ::2, ::2], weight=torch.tensor([1.0, 4.0, 4.0, 4.0])
        )
        size = out.softmax(1)[:, 1:].sum((2, 3))
        target = torch.stack([(b[:, ::2, ::2] == i).sum((1, 2)) for i in [1, 2, 3]], 1)
        loss = (
            loss + ((size / target.clamp_min(1) - 1) ** 2).mean() * 0.3
            if step > 200
            else loss
        )
        if step == 500:
            opt.param_groups[0]["lr"] = 0.002
        opt.zero_grad()
        loss.backward()
        opt.step()

    return net.eval()


@torch.no_grad()
def maps(ims, net):
    return np.concatenate(
        [
            net(
                torch.tensor(
                    np.stack([channels(im) for im in ims[i : i + 8]])
                ).contiguous(memory_format=torch.channels_last)
            )
            .softmax(1)[:, 1:]
            .numpy()
            for i in range(0, len(ims), 8)
        ]
    )


def gradient_points(image, pattern, count):
    def gradient(im):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        a, b = [cv.Sobel(gray, cv.CV_32F, i, 1 - i) for i in (1, 0)]
        mag = np.hypot(a, b) + 80
        return a / mag, b / mag

    score = sum(
        cv.filter2D(v, cv.CV_32F, k)
        for v, k in zip(gradient(sets.planes(image)[0]), gradient(pattern), strict=True)
    )
    points = []
    for _ in range(count + 1):
        _, _, _, center = cv.minMaxLoc(score)
        points.append(center)
        cv.circle(score, center, len(pattern) // 2, -1000, -1)
    return np.array(points)


def rays(image, centers, radius):
    angle = np.arange(72) * 2 * np.pi / 72
    directions = np.stack([np.cos(angle), np.sin(angle)], 1)
    xy = (
        centers[:, None, None, :2]
        + directions[None, :, None, :]
        * np.linspace(0, 1.3, 27)[None, None, :, None]
        * radius
    )
    xy = (xy + 0.5) * np.array(image.shape[1::-1]) / [256, 192] - 0.5
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return cv.remap(
        gray, xy.astype("f").reshape(-1, 27, 2), None, cv.INTER_LINEAR
    ).reshape(len(centers), 72, 27)


def normalize(raw):
    return torch.tensor(raw.astype("f") / 128 - 1)


@torch.random.fork_rng(devices=[])
def ray_model(samples, seed, types=None):
    """Learn presence against spare peaks, or identity from provisional types."""
    torch.manual_seed(seed)
    x = normalize(samples)
    labels = None if types is None else torch.tensor(types.astype("f"))
    net = nn.Sequential(
        nn.Linear(27, 24),
        nn.SiLU(),
        nn.Linear(24, 12),
        nn.SiLU(),
        nn.Linear(12, 1),
        nn.Sigmoid(),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(220 if labels is None else 250):
        ids = torch.randint(len(x), (16 if labels is None else 24,))
        p = net(x[ids]).squeeze(-1)
        if labels is None:
            loss = (1 - p[:, :-1]).square().mean() + p[:, -1].square().mean()
        else:
            loss = (p - labels[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def refine(image, points, radius, net):
    offsets = np.indices((7, 7)).reshape(2, -1).T - 3
    centers = points[:, None, :2] + offsets
    raw = rays(image, centers.reshape(-1, 2), radius).reshape(len(points), -1, 72, 27)
    scores = net(normalize(raw)).numpy()[..., 0]
    idx = np.arange(len(points))
    best = scores.mean(2).argmax(1)
    return centers[idx, best], raw[idx, best], scores[idx, best]


def gap(shape, centers, raw, radius):
    # The least supported item must also have the weakest segment of rim.
    peaks = raw[:, :, 9:25].max(2).astype("f")
    signal = np.mean([np.roll(peaks, k, axis=1) for k in range(-3, 4)], axis=0)
    j, t = np.unravel_index(signal.argmin(), signal.shape)
    if j != len(raw) - 1 or signal[j, t] >= 90:
        return None
    mask = np.zeros(shape, "B")
    for k in range(t - 18, t + 19):
        if signal[j, k % 72] < 115:
            angle = k * np.pi / 36
            xy = (
                (
                    centers[j]
                    + 0.5
                    + 0.75 * radius * np.array([np.cos(angle), np.sin(angle)])
                )
                * shape[::-1]
                / [256, 192]
            )
            cv.circle(
                mask,
                tuple(np.rint(xy).astype(int)),
                round(0.35 * radius * shape[1] / 256),
                1,
                -1,
            )
    return mask > 0


def foreground(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    texture = cv.blur(abs(gray - cv.blur(gray, (5, 5))), (9, 9))
    return (texture > 10) | (gray > 155), gray


def color(image):
    b, g, r = cv.split(image.astype("f"))
    return cv.blur(np.hypot(g * 2 - b - r, b - r), (7, 7))


@torch.no_grad()
def replacement(
    image, record, identity, area, expected, reliable, region, inner, radius, limits
):
    confidence, minimum, color_limit = limits
    centers, raw, scores = record
    keep = np.argsort(-scores.mean(1))[:-1]
    visible, gray = foreground(image)
    if area < 0.75 and (visible & inner).sum() < minimum:
        return None
    chroma = color(image)
    if chroma[inner].max() > color_limit:
        return (
            cv.dilate(
                np.uint8((chroma > 0.8 * color_limit) & inner), np.ones((9, 9), "B")
            )
            > 0
        )
    if scores[keep[-1]].mean() < confidence:
        return None
    likelihood = identity(normalize(raw)).numpy()[..., 0]
    types = (likelihood * scores).sum(1) / scores.sum(1).clip(1e-6)
    if reliable and (types[keep] > 0.5).sum() != expected:
        return None
    missing = gap(region.shape, centers[keep], raw[keep], radius)
    if missing is not None:
        return missing
    return visible & region & (inner | (gray < 100))


def review(
    images,
    group,
    result,
    pairs,
    indices,
    seed,
    *,
    package_surfaces=False,
    component_edits=False,
    visibility=None,
):
    """Review inventory alarms and optionally inspect package surfaces."""
    from . import site_template_completion as template

    train, val, test = images
    points, limit, radius, _, _ = result
    pattern = template.template(group, train)
    features = [
        template.features(batch, pts, radius)
        for batch, pts in zip(images[:2], points[:2], strict=True)
    ]
    expected, codes = template.partition(features)
    region = template.enclosure(points[0], radius, train.shape[1:3])
    width = max(1, round(radius * region.shape[1] / 256))
    inner = cv.erode(region.astype("B"), np.ones((2 * width - 1,) * 2, "B")) > 0
    if not inner.any():
        return lambda i, mask, complete=False: mask
    x = torch.tensor(np.stack([channels(train[i]) for i in indices]))
    y = torch.tensor(
        np.stack(
            [
                target_map(train[i], pair, points[0][i, :-1], codes[0][i], radius)
                for i, pair in zip(indices, pairs, strict=True)
            ]
        ),
        dtype=torch.long,
    )
    model = fit(x, y, seed)

    def locate(im):
        return gradient_points(im, pattern, group.count)

    presence = ray_model(np.stack([rays(im, locate(im), radius) for im in train]), seed)
    identity = ray_model(
        np.stack(
            [rays(im, p[:-1], radius) for im, p in zip(train, points[0], strict=True)]
        ),
        seed,
        codes[0],
    )

    def record(im):
        return refine(im, locate(im), radius, presence)

    validation = maps(val, model)[:, 2]
    typical = np.median(validation.sum((1, 2)))
    if typical <= 0:
        return lambda i, mask, complete=False: mask
    if visibility is not None:
        visibility.append((validation, lambda image: maps([image], model)[0, 2]))
    limits = (
        np.percentile([record(im)[2][-1].mean() for im in val], 90),
        np.percentile([(foreground(im)[0] & inner).sum() for im in val], 5),
        max(color(im)[inner].max() for im in val),
    )

    inspect = None
    if package_surfaces:
        from . import site_package_surfaces

        inspect = site_package_surfaces.calibrate(train, val, width, region, model)

    def update(i, mask, complete=False):
        whole = np.array_equal(mask, region)
        if not whole and inspect is None:
            return mask
        im = test[i]
        prob = maps([im], model)[0]
        if not whole:
            return inspect(im, mask, False, prob, None)
        recorded = record(im)
        amount = prob[2].sum() / typical
        updated = replacement(
            im,
            recorded,
            identity,
            amount,
            expected,
            points[2][i, -2, 2] > limit,
            region,
            inner,
            radius,
            limits,
        )
        if updated is None:
            return available(im, region, prob, radius)
        if inspect is None:
            return updated
        visible, gray = foreground(im)
        bulk = np.array_equal(updated, visible & region & (inner | (gray < 100)))
        return inspect(im, updated, bulk, prob, recorded[0][:-1], complete=complete)

    if component_edits and inspect is not None:
        from . import site_component_edits

        edits = site_component_edits.train_review(images, points, radius, seed)
        if edits is not None:
            return lambda i, mask, complete=False: edits(i, update(i, mask, complete))
    return update


def available(image, region, prob, radius):
    """Expand toward visible packaging and exclude already occupied pixels."""
    if region.all() or not region.any():
        return region
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    level = np.sqrt(float(np.median(gray[~region])) * float(np.median(gray[region])))
    covered = gray > level
    bounds = []
    for axis, n in enumerate((256, 192)):
        freq = covered.mean(axis)
        valid = freq > freq.max() * 0.5
        lo, hi = np.where(region.any(axis))[0][[0, -1]]
        margin = round(radius * len(freq) / n)
        start = max(0, lo - margin)
        stop = min(len(freq) - 1, hi + margin)
        while lo > start and valid[lo - 1]:
            lo -= 1
        while hi < stop and valid[hi + 1]:
            hi += 1
        bounds.append(slice(lo, hi + 1))
    free = np.zeros_like(region)
    free[bounds[1], bounds[0]] = True
    free &= covered & (cv.resize(prob.sum(0), gray.shape[::-1]) < 0.5)
    return free if free.any() else region
