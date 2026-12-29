"""Learn local departures within previously discovered material regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_interior_memory as interior
from . import site_part_inventory as inventory
from .site_patch_location import resize


def measurements(small, cell, distance):
    b, g, r = cv.split(small.astype("f"))
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype("f")
    a = [gray, (r - g), (g - b), np.minimum(distance, 2)]
    high = abs(gray - cv.GaussianBlur(gray, (5, 5), 1))
    for k in (3, 9, 17):
        a.extend(
            [
                cv.blur(high, (k, k)),
                cv.blur(gray, (k, k)),
                cv.blur(r - g, (k, k)),
                cv.blur(g - b, (k, k)),
            ]
        )
    return np.stack(a, -1)[cell]


@torch.random.fork_rng(devices=[])
def learn(batch, seed, objects):
    x = torch.tensor(np.concatenate([a[::7] for a in batch]))
    mean = x.mean(0)
    std = x.std(0).clamp_min(0.01)
    x = (x - mean) / std
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1100):
        a = x[torch.randint(len(x), (512,))]
        b = a.clone()
        if objects:
            b[:, 3] = a[torch.randperm(len(a)), 3]
        else:
            b[384:, 1::4] += torch.randn(128, 1) * 2
            b[384:, 2::4] += torch.randn(128, 1) * 2
            b[256:384, 5::4] += torch.randn(128, 1) * 2
        b[:256] = a[:256] + torch.randn_like(a[:256]) * 0.4
        b[256:384, 4::4] = (
            a[256:384, 4::4] * 2 + 1 if objects else a[256:384, 4::4] * 0.3 - 1
        )
        loss = (
            nn.functional.softplus(net(a)).mean()
            + nn.functional.softplus(-net(b)).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, std


@torch.no_grad()
def response(model, data, cell):
    net, mean, std = model
    z = np.zeros_like(cell, dtype="f")
    z[cell] = net((torch.tensor(data) - mean) / std).numpy()[:, 0].clip(-4, 12)
    return interior.strongest(cv.blur(z, (3, 3)), 1)


def exterior(data, cell):
    z = np.zeros_like(cell, dtype="f")
    z[cell] = (
        (data[:, 0] > 175)
        * (data[:, 3] > 1.03)
        * (data[:, 1] < 50)
        * np.clip(data[:, 4], 0.5, 4)
    )
    return interior.strongest(cv.blur(z, (7, 7)), 0.6)


def dark(data, cell):
    z = np.zeros_like(cell, dtype="f")
    z[cell] = np.minimum((85 - data[:, 13]) / 10, 7 - data[:, 12]) * (data[:, 3] > 0.3)
    return interior.strongest(z, 0.25)


def fit_material(train, val, cell, seed):
    distance = cv.distanceTransform(cell.astype("B"), cv.DIST_L2, 5) / 15

    def observe(im):
        return measurements(
            cv.resize(im, cell.shape[::-1], interpolation=cv.INTER_AREA), cell, distance
        )

    model = learn([observe(im) for im in train[::4]], seed, False)
    held = [observe(im) for im in val]
    limit = max(response(model, a, cell)[0] for a in held)
    low = max(dark(a, cell)[0] for a in held)

    def propose(im, prior):
        a = observe(im)
        s, m = dark(a, cell)
        if s > 1.5 * low and m.sum() < cell.sum() * 0.2:
            return m
        s, m = response(model, a, cell)
        if s > limit * (0.7 if prior else 1.1) and m.sum() < cell.sum() * 0.15:
            return cv.dilate(m.astype("B"), np.ones((3, 3), "B")) > 0
        return None

    return propose


def fit_items(train, val, test, cell, params, seed):
    count, radius = params
    axis = int(np.argmax(np.ptp(np.column_stack(np.where(cell))[:, ::-1], axis=0)))
    y, x = np.indices(cell.shape, dtype="f")

    def small(im):
        return cv.resize(im, cell.shape[::-1], interpolation=cv.INTER_AREA)

    def ordered(points):
        return np.array(sorted(points, key=lambda q: q[axis]))[:, :2]

    reference = [interior.centers(small(im), cell, count, radius) for im in train[::4]]
    if any(p is None for p in reference):
        return None
    positions = np.stack([ordered(p) for p in reference])
    center = positions.mean(0)
    spread = positions.std(0).clip(3)

    def cost(points):
        return np.sum(((ordered(points) - center) / spread) ** 2)

    def observe(im):
        image = small(im)
        points = interior.centers(image, cell, count, radius)
        if points is None:
            return None
        strength = points[-1][2]
        # A fragment can displace a real item. Check one alternative arrangement.
        if np.min(np.diff(ordered(points)[:, axis])) <= radius:
            candidates = interior.centers(image, cell, count + 1, radius)
            if candidates:
                points = min(
                    [candidates[:k] + candidates[k + 1 :] for k in range(count + 1)],
                    key=cost,
                )
        d = np.minimum.reduce([np.hypot(y - v, x - u) for u, v, _ in points]) / radius
        a = measurements(image, cell, d)
        items = np.stack(
            [
                np.mean(
                    a[((x[cell] - u) ** 2 + (y[cell] - v) ** 2) < (0.69 * radius) ** 2][
                        :, [0, 1, 2, 4, 8]
                    ],
                    0,
                )
                for u, v, _ in points
            ]
        )
        return strength, points[-1][2], a, items

    samples = [observe(im) for batch in (train[::4], val, test) for im in batch]
    n = len(reference)
    stop = n + len(val)
    if any(row is None for row in samples[:stop]):
        return None
    items = np.stack([s[3] if s is not None else samples[0][3] for s in samples])
    votes = inventory.counts(items[:n], items, seed)
    expected = round(float(np.median(votes[:n])))
    if not 0 < expected < count:
        return None
    model = learn([s[2] for s in samples[:n]], seed, True)
    held = samples[n:stop]
    floor = min(s[0] for s in held)
    limits = [
        response(model, a, cell)[0] for _, strength, a, _ in held if strength >= floor
    ]
    if not limits:
        return None
    limit = max(limits)
    dim = min(s[2][:, 0].mean() for s in held)

    def propose(i, prior, whole):
        if samples[stop + i] is None:
            return None
        _, strength, a, _ = samples[stop + i]
        if strength < floor:
            return None
        good = abs(votes[stop + i] - expected) < 0.5
        s, m = response(model, a, cell)
        if prior:
            if not (s > limit and (good or a[:, 0].mean() < dim * 0.9 or whole)):
                if not good:
                    return None
                if s < limit * 0.5:
                    s, m = exterior(a, cell)
                    if s < 100:
                        return None
        elif not (s > limit * 3 and good):
            return None
        if m is None:
            return None
        return cv.dilate(m.astype("B"), np.ones((5, 5), "B")) > 0

    return propose


def review(images, group, cells, regions, seed, previous):
    train, val, test = images
    shape = group.regions(train[0])[1].shape
    points = np.stack([inventory.peaks(im, group) for im in train])
    changes = {}
    for parent, cell in zip(cells, resize(cells, shape), strict=True):
        children = regions[(regions & parent).any((1, 2))]
        params = inventory.scale(points, cell)
        if params is not None and len(children) == 1:
            items = fit_items(train, val, test, cell, params, seed)
            if items is None:
                continue
        elif len(children) > 1:
            items = None
            material = fit_material(train, val, cell, seed)
        else:
            continue
        for i, im in enumerate(test):
            prior = previous[i]
            full = (
                parent
                if prior.shape == parent.shape
                else resize([parent], prior.shape)[0]
            )
            broad = prior.any()
            if broad and (
                (prior & full).sum() < 0.25 * full.sum()
                or (prior & full).sum() < 0.7 * prior.sum()
            ):
                continue
            if items is not None:
                mask = items(i, broad, np.array_equal(prior, full))
            else:
                mask = material(im, broad)
            if mask is not None:
                changes[i] = mask
    return changes
