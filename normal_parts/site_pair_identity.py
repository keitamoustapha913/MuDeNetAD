"""Learn complementary identities from healthy pairs in two visual representations."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def pair_search(field, sizes, width):
    p = field.sum(0).clip(0, 1)
    h, w = p.shape
    scale = 0.5
    work = cv.resize(p, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    proposals = []
    for angle in range(0, 180, 5):
        m = cv.getRotationMatrix2D((w / 4, h / 4), angle, 1)
        rot = cv.warpAffine(work, m, (w // 2, h // 2))
        inv = cv.invertAffineTransform(m)
        for length in sizes:
            d = round(width * scale)
            k = round(length * scale)
            scores = cv.boxFilter(rot, -1, (k, d), borderType=cv.BORDER_CONSTANT)
            outer = cv.boxFilter(rot, -1, (k + 2 * d, d), borderType=cv.BORDER_CONSTANT)
            scores = scores - 0.4 * ((k + 2 * d) * outer - k * scores) / (2 * d)
            for rep in range(2):
                _, peak, _, (x, y) = cv.minMaxLoc(scores)
                a, b = (inv @ np.array([x, y, 1])) / scale
                proposals.append((peak, a, b, angle, length))
                cv.rectangle(scores, (x - k // 2, y - d), (x + k // 2, y + d), -1, -1)
    out = []
    mask = np.zeros_like(p, "B")
    for score, x, y, angle, length in sorted(proposals, reverse=True):
        box = cv.boxPoints(((x, y), (length, width), angle)).round().astype("i")
        pix = cv.fillConvexPoly(np.zeros_like(mask), box, 1)
        if (pix & mask).sum() > pix.sum() * 0.22:
            continue
        mask |= pix
        out.append((score, x, y, angle, length))
        if len(out) == 2:
            break
    if len(out) < 2:
        raise ValueError("No second distinct proposal")
    return np.array(out)


def width_from_masks(labels):
    values = [
        min(cv.minAreaRect(np.column_stack(np.where(m == c)).astype("f"))[1])
        for m in labels
        for c in [1, 2]
    ]
    return max(2, round(float(np.median(values))))


def profile(field, part, sizes, width):
    score, x, y, angle, length = part
    a = np.deg2rad(angle)
    u, v = np.meshgrid(
        np.linspace(-max(sizes) * 0.7, max(sizes) * 0.7, 48),
        np.linspace(-width * 0.45, width * 0.45, 9),
    )
    xx = (x + u * np.cos(a) - v * np.sin(a)).astype("f")
    yy = (y + u * np.sin(a) + v * np.cos(a)).astype("f")
    lines = np.stack([cv.remap(p, xx, yy, cv.INTER_LINEAR).mean(0) for p in field])
    folded = (lines[:, :24] + lines[:, ::-1][:, :24]) * 0.5
    return np.r_[folded.flatten(), score, length / max(sizes)].astype("f")


def sample_pairs(fields, sizes, width):
    samples = []
    for field in fields:
        pair = pair_search(field, sizes, width)
        samples.append(
            (np.stack([profile(field, z, sizes, width) for z in pair]), pair)
        )
    return tuple(np.stack(row) for row in zip(*samples, strict=True))


@torch.random.fork_rng(devices=[])
def fit_identity(inputs, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(inputs)
    avg = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.05)
    t = (x - avg) / std
    net = nn.Sequential(nn.Linear(x.size(-1), 24), nn.SiLU(), nn.Linear(24, 1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        z = net(t).squeeze(-1)
        prob = z.sigmoid()
        cost = ((prob.sum(1) - 1) ** 2).mean() + 0.5 * (prob * (1 - prob)).mean()
        optim.zero_grad()
        cost.backward()
        optim.step()

    def apply(t):
        with torch.no_grad():
            return net((torch.from_numpy(t) - avg) / std).squeeze(-1).sigmoid().numpy()

    return apply


def rotated_crop(im, x, y, a, us, vs):
    u, v = np.meshgrid(us, vs)
    angle = np.deg2rad(a)
    return cv.remap(
        im,
        (x + u * np.cos(angle) - v * np.sin(angle)).astype("f"),
        (y + u * np.sin(angle) + v * np.cos(angle)).astype("f"),
        cv.INTER_LINEAR,
    )


def learn_templates(images, labels, sizes, width):
    result = []
    for c, length in enumerate(sizes, 1):
        crops = []
        for im, m in zip(images, labels, strict=True):
            (x, y), (w, h), a = cv.minAreaRect(
                np.column_stack(np.where(m == c)[::-1]).astype("f")
            )
            if w < h:
                a += 90
            patch0 = rotated_crop(
                im,
                x,
                y,
                a,
                np.arange(-length // 2 - width // 2, length // 2 + width // 2 + 1),
                np.arange(-width, width + 1),
            )
            z0 = patch0[:, width // 2 : -width // 2]
            if z0[:, :width].mean() < z0[:, -width:].mean():
                patch0 = patch0[::-1, ::-1]
            crops.append(patch0)
        result.append(np.median(crops, 0).astype("f"))
    return result


def align_part(im, part, templates, sizes, width):
    _, x, y, angle, _ = part
    best = (-2,)
    both = []
    for length, tmpl0 in zip(sizes, templates, strict=True):
        top = (-2,)
        for a0 in (angle - 5, angle, angle + 5):
            d0 = max(sizes)
            crop0 = rotated_crop(
                im,
                x,
                y,
                a0,
                np.arange(-d0, d0 + 1),
                np.arange(-width * 2, width * 2 + 1),
            ).astype("f")
            for side in [1, -1]:
                val = cv.matchTemplate(
                    crop0, tmpl0[::side, ::side], cv.TM_CCOEFF_NORMED
                )
                _, sc, _, (u, v) = cv.minMaxLoc(val)
                start = u - d0 + tmpl0.shape[1] // 2 - side * length / 2
                offset = v - width
                ax = np.deg2rad(a0)
                top = max(
                    top,
                    (
                        sc,
                        x + start * np.cos(ax) - offset * np.sin(ax),
                        y + offset * np.cos(ax) + start * np.sin(ax),
                        a0 + (180 if side < 0 else 0),
                        length,
                    ),
                )
        best = max(best, top)
        both.append(top[0])
    return [*both, *best[1:]]


def align_pairs(images, pairs, tm, sizes, width):
    return np.array(
        [
            [align_part(im, part, tm, sizes, width) for part in pair]
            for im, pair in zip(images, pairs, strict=True)
        ]
    )


def aligned_features(images, parts, sizes, width):
    us = np.linspace(0, max(sizes) + width, 48)
    vs = np.linspace(-width, width, 15)
    out = []
    for im, pair in zip(images, parts, strict=True):
        rows = []
        for _, _, x, y, a, l in pair:
            crop = rotated_crop(im, x, y, a, us, vs).astype("f")
            center = crop[5:10].mean(0)
            edge = (crop[:3] + crop[-3:]).mean(0) * 0.5
            rows.append(np.r_[center - edge, crop.std(0)])
        out.append(rows)
    return np.array(out)


def endmask(im, parts, sizes, width):
    mask0 = np.zeros_like(im)
    for _, _, x, y, a, l in parts:
        u = np.mean(sizes)
        center = (x + np.cos(np.deg2rad(a)) * u, y + np.sin(np.deg2rad(a)) * u)
        box = cv.boxPoints(
            (center, (float(max(sizes) - min(sizes)), float(width * 0.8)), float(a))
        )
        cv.fillConvexPoly(mask0, np.int32(np.rint(box)), 1)
    return mask0


def describe(images, fields, templates, sizes, width):
    profiles, proposals = sample_pairs(fields, sizes, width)
    aligned = align_pairs(images, proposals, templates, sizes, width)
    return aligned_features(images, aligned, sizes, width), profiles[:, :, :-2], aligned


def decisions(train, test, seed):
    """Both networks are trained solely on within-photo complementarity."""
    a, b, pair = test
    image = fit_identity(train[0], seed)
    field = fit_identity(train[1], seed)
    same = pair[:, 0, -1] == pair[:, 1, -1]
    good = pair[:, :, :2].max(2).min(1) > 0.6
    gray = abs(image(a).sum(1) - 1) > 0.5
    support = abs(field(b).sum(1) - 1) > 0.5
    return np.stack(
        [
            same,
            gray,
            gray & same,
            gray & good,
            gray & good & same,
            gray & support,
            gray & good & support,
        ],
        1,
    )


def review(
    previous,
    images,
    labels,
    clean_fields,
    queries,
    fields,
    sizes,
    seed,
    *,
    alignment=None,
):
    width = width_from_masks(labels)
    templates = learn_templates(images, labels, sizes, width)
    train = describe(images, clean_fields, templates, sizes, width)
    test = describe(queries, fields, templates, sizes, width)
    if alignment is not None:
        alignment.extend((train[2], test[2], width))
    flags = decisions(train, test, seed)

    def predict(i, prev, broad):
        incoming = previous(i, prev, broad)[-1]
        if incoming.any() or not flags[i].any():
            return [incoming] * 8
        mask = (
            endmask(queries[i], test[2][i], sizes, width)
            .repeat(2, 0)
            .repeat(2, 1)
            .astype(bool)
        )
        return [incoming] + [mask if alarm else incoming for alarm in flags[i]]

    return predict


def swap_check(identity, inputs, aligned, labels):
    """Match proposals to clear validation components before crossing photos."""
    centers = np.stack(
        [
            [np.column_stack(np.where(mask == c)[::-1]).mean(0) for c in (1, 2)]
            for mask in labels
        ]
    )
    angle = np.deg2rad(aligned[:, :, 4])
    direction = np.stack([np.cos(angle), np.sin(angle)], 2)
    detected = aligned[:, :, 2:4] + direction * aligned[:, :, 5:] * 0.5
    direct = np.linalg.norm(detected - centers, axis=2).sum(1)
    reverse = np.linalg.norm(detected[:, ::-1] - centers, axis=2).sum(1)
    prediction = identity(inputs).copy()
    flip = direct > reverse
    prediction[flip] = prediction[flip, ::-1]
    normal = abs(prediction.sum(1) - 1) > 0.5
    swapped = abs(prediction + np.roll(prediction, 1, axis=0) - 1) > 0.5
    return len(normal), int(normal.sum()), *map(int, swapped.sum(0))


def validate_pairs(
    images, labels, fields, sizes, seed, validation, valid_fields, masks
):
    width = width_from_masks(labels)
    templates = learn_templates(images, labels, sizes, width)
    train = describe(images, fields, templates, sizes, width)
    valid = describe(validation, valid_fields, templates, sizes, width)
    return [
        swap_check(fit_identity(train[i], seed), valid[i], valid[2], masks)
        for i in range(2)
    ]
