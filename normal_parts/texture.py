"""Verify elongated matches using periodic texture and localize unexplained edges."""

import cv2 as cv
import numpy as np

STRIP_SIZE = 166
STRIP_LENGTH = 7.5
SAMPLES_PER_RADIUS = (STRIP_SIZE - 1) / STRIP_LENGTH


def strips(image, candidates, r):
    ends = candidates[:, 2:].reshape(-1, 2, 2) + r / 10
    direction = ends[:, 1] - ends[:, 0]
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1)
    normal = direction[:, ::-1] * [-1, 1]
    across = np.linspace(-0.68, 0.68, 31)
    along = np.linspace(0, STRIP_LENGTH, STRIP_SIZE)
    grid = ends[:, None, None, 0, :] + r * (
        direction[:, None, None, :] * along[None, None, :, None]
        + normal[:, None, None, :] * across[None, :, None, None]
    )
    return (
        cv.remap(
            image, grid.astype("f").reshape(-1, len(along), 2), None, cv.INTER_LINEAR
        )
        .reshape(len(ends), len(across), -1)
        .astype("f")
    )


def spectrum(crops):
    signal = crops[:, 9:22, 36:106]
    window = np.hanning(signal.shape[-1])
    tapered = (signal - signal.mean(2, keepdims=True)) * window
    return np.abs(np.fft.rfft(tapered, n=128)).mean(1) / window.sum()


def frequencies(samples):
    # Recurrent spectral peaks across independent patches identify periodic
    # texture. Ignore the slow intensity trend along a part.
    hist = np.bincount(
        np.argmax(samples[:, 12:], axis=1) + 12, minlength=samples.shape[1]
    )
    modes = []
    while hist.max() > 0.08 * len(samples):
        k = hist.argmax()
        modes.extend(range(max(0, k - 2), min(len(hist), k + 3)))
        hist[max(0, k - 4) : k + 5] = 0
    return modes


def rerank(image, proposals, r, frequencies, limit=2):
    lines = np.array(sorted(proposals, reverse=True)[:45])
    if not len(lines):
        return []
    crops = strips(image, lines, r)
    power = (
        spectrum(crops)[:, frequencies].max(1) if frequencies else np.zeros(len(lines))
    )
    mid = crops[:, 8:23, 32:102].mean((1, 2))
    extension = crops[:, 8:23, 118:155].mean((1, 2))
    head = crops[:, :, 2:25].mean((1, 2))
    long = np.linalg.norm(lines[:, 2:4] - lines[:, 4:], axis=1) > 6 * r
    score = (
        lines[:, 0]
        + 0.15 * np.clip((power - 2) / 2, 0, 1)
        + 0.14 * np.clip((head - 85) / 70, 0, 1)
        + 0.11 * np.clip((mid - 85) / 70, 0, 1)
        + np.where(
            long,
            0.14 * np.clip((extension - 80) / 55, 0, 1),
            -0.08 * np.clip((extension - 80) / 55, 0, 1),
        )
    )
    lines[:, 0] = score
    result = []
    samples = []
    for p in lines[np.argsort(-score)]:
        points = np.linspace(*p[2:].reshape(2, 2), 10)
        for previous in samples:
            gap = np.linalg.norm(points[:, None] - previous[None, :], axis=-1).min(1)
            if (
                (gap < 0.73 * r).sum() > 2
                or gap.mean() < 1.18 * r
                or np.linalg.norm(points[0] - previous[0]) < 1.18 * r
            ):
                break
        else:
            samples.append(points)
            result.append(p)
            if len(result) == limit:
                break
    return result


def unaccounted(im, disks, lines, r, area):
    if len(lines) < 2:
        return None
    valid = cv.erode(area, np.ones((round(r * 1.6),) * 2, "uint8"))
    for _, x, y in disks:
        cv.circle(valid, (int(x), int(y)), round(1.18 * r), 0, -1)
    for line in lines:
        p, q = np.rint(line[2:] + r / 10).astype(int).reshape(2, 2)
        cv.line(valid, p, q, 0, round(r * 1.7))
        cv.circle(valid, (p * 0.88 + q * 0.12).astype(int), round(1.23 * r), 0, -1)
    grad = cv.absdiff(im, cv.GaussianBlur(im, (9, 9), 2))
    mask = np.uint8((valid > 0) & (grad > 13))
    edge = cv.dilate(mask, np.ones((9, 9), "uint8"))
    best = r * r * 1.1
    region = None
    for c in cv.findContours(edge, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        if cv.contourArea(c) < best:
            continue
        hull = cv.convexHull(c)
        support = cv.fillConvexPoly(np.zeros_like(im), hull, 1)
        n = np.sum(mask * support)
        width, length = sorted(cv.minAreaRect(c)[1])
        narrow = length > 4 * r and width < r * 1.25
        if lines[1][0] < 0.95 and not narrow:
            continue
        if n > best:
            region = cv.erode(support, np.ones((11, 11), "uint8")) > 0
            if narrow:
                region &= cv.dilate(mask, np.ones((5, 5), "uint8")) > 0
            elif length > 6 * r:
                region = cv.erode(np.uint8(region), np.ones((5, 5), "uint8")) > 0
            best = n
    if region is not None:
        return region
    if lines[1][0] < 0.95:
        return None
    # Faint textures can have few strong edges but many weak ones. Restrict
    # this test to the interior to avoid reflections at the enclosure rim.
    margin = round(0.16 * min(cv.boundingRect(area)[2:]))
    inside = cv.erode(area, np.ones((margin * 2 + 1,) * 2, "uint8"))
    observed = cv.erode(valid, np.ones((3, 3), "uint8")) & inside
    # Only use weak dark edges away from wrinkles near the enclosure.
    smooth = cv.GaussianBlur(im, (9, 9), 2)
    dark = cv.blur(np.float32((valid > 0) & (grad > 5) & (smooth < 50)), (17, 17))
    dark *= cv.erode(inside, np.ones((r, r), "uint8"))
    _, peak, _, (x, y) = cv.minMaxLoc(dark)
    if peak > 0.24:
        _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(dark > 0.07))
        idx = labels[y, x]
        if stats[idx, -1] > r * r:
            return labels == idx
    weak = cv.blur(np.float32((observed > 0) & (grad > 6) & (im < 153)), (13, 13))
    blocks = cv.morphologyEx(
        np.uint8(weak > 0.21), cv.MORPH_CLOSE, np.ones((7, 7), "uint8")
    )
    for c in cv.findContours(blocks, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        (x, y), (w, h), _angle = cv.minAreaRect(c)
        if cv.contourArea(c) < 2 * r * r:
            continue
        support = cv.fillConvexPoly(np.zeros_like(im), cv.convexHull(c), 1)
        if max(w, h) > 4 * r:
            support = cv.dilate(support, np.ones((13, 13), "uint8"))
        return support > 0
    return None


def end_contrast(im, lines, r):
    confident = np.asarray([line for line in lines if line[0] > 0.95])
    if not len(confident):
        return []
    crops = strips(im, confident, r)
    contrast = crops[:, :, 2:25].std(1).mean(1)
    return list(zip(contrast, confident))


def low_contrast_end(im, lines, r, limit):
    for contrast, line in end_contrast(im, lines, r):
        if contrast >= limit:
            continue
        crop = strips(im, line[None], r)
        if spectrum(crop)[:, 12:].max() < 2:
            continue
        a, b = line[2:].reshape(2, 2) + r / 10
        center = a + (b - a) / np.linalg.norm(b - a) * r * 0.58
        return tuple(np.rint(center).astype(int))
    return None


def reflections(im, disks, r, area):
    clean = im * area
    for _, x, y in disks:
        cv.circle(clean, (int(x), int(y)), round(1.09 * r), 0, -1)
    size = round(1.23 * r)
    heat = cv.boxFilter(np.float32(clean >= 250), -1, (size, size), normalize=False)
    _, _, _, peak = cv.minMaxLoc(heat)
    cv.circle(heat, peak, round(r * 2.1), 0, -1)
    return heat.max(), peak, clean


def missing_end(im, disks, r, area, lines, limit):
    second, peak, clean = reflections(im, disks, r, area)
    if second >= limit or not len(lines):
        return None
    match = min(lines, key=lambda line: np.linalg.norm(line[2:4] - peak))
    if np.linalg.norm(match[2:4] - peak) > r * 1.35:
        return None
    p, q = np.rint(match[2:] + r / 10).astype(int).reshape(2, 2)
    cv.line(clean, p, q, 0, round(r * 1.4))
    cv.circle(clean, peak, round(r * 1.18), 0, -1)
    # Look for the periodic shaft left after explaining intact parts.
    binary = cv.morphologyEx(
        np.uint8(clean > 115), cv.MORPH_CLOSE, np.ones((7, 7), "uint8")
    )
    for c in cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        (x, y), (w, h), angle = cv.minAreaRect(c)
        if h > w:
            w, h, angle = h, w, angle + 90
        if w < 3 * r or not 0.55 * r < h < 1.1 * r or cv.contourArea(c) < 0.4 * w * h:
            continue
        axis = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        tips = np.array([x, y]) + np.array([[-1], [1]]) * axis * (w / 2 - r * 0.3)
        # The brighter end is more consistent with the normal reflective end.
        values = [
            cv.getRectSubPix(clean, (13, 13), tuple(t.astype(float))).mean()
            for t in tips
        ]
        direction = 1 if values[1] > values[0] else -1
        center = np.array([x, y]) + axis * direction * (w / 2 + r * 0.72)
        return tuple(np.rint(center).astype(int))
    return None


def narrow_match(im, lines, r):
    """Check weak matches for a bright ridge narrower than the normal core."""
    for line in lines:
        if line[0] >= 0.95:
            continue
        p, q = np.asarray(line[2:]).reshape(2, 2) + r / 10
        along = (q - p) / np.linalg.norm(q - p)
        across = along[::-1] * [-1, 1]
        xy = (
            p
            + np.arange(-r, 8 * r)[None, :, None] * along
            + np.arange(-r, r + 1)[:, None, None] * across
        )
        strip = cv.remap(im, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
        profile = strip[:, r : 6 * r].mean(1)
        d = round(r * 0.23)
        contrast = profile[d:-d] - np.maximum(profile[: -2 * d], profile[2 * d :])
        if contrast.max() < 65:
            continue
        j = contrast.argmax() + d
        response = strip[j - 2 : j + 3].mean(0) - np.maximum(strip[j - d], strip[j + d])
        xs = np.flatnonzero(cv.blur(response[None], (7, 1))[0] > 23)
        if len(xs) < 4 * r:
            continue
        a, b = np.rint(xy[j, xs[[0, -1]]]).astype(int)
        return cv.line(np.zeros_like(im), a, b, 1, round(r * 0.3)) > 0
    return None


def surface_changes(image, lines, r):
    """Compare the coverage of warm highlights in adjacent windows."""
    for line in lines:
        if line[0] < 0.95:
            continue
        p, q = np.asarray(line[2:]).reshape(2, 2) + r / 10
        length = np.linalg.norm(q - p)
        u = (q - p) / length
        v = u[::-1] * [-1, 1]
        xy = (
            p
            + np.arange(round(1.45 * r), round(length) - 3)[None, :, None] * u
            + np.arange(-9, 10)[:, None, None] * v
        )
        if xy.shape[1] < 32:
            continue
        b, g, red = cv.split(
            cv.remap(image, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
        )
        warm = ((g > 170) & (red > b + 8)).mean(0)
        profile = cv.blur(warm[None], (13, 1))[0]
        change = np.abs(profile[23:-6] - profile[6:-23]).max()
        yield change, profile, xy


def worn_surface(image, lines, r, limit):
    for change, profile, xy in surface_changes(image, lines, r):
        if change <= limit:
            continue
        supported = profile > 0.45 * profile.max()
        if supported[0]:
            # A damaged terminal can reverse the orientation estimate.
            step = xy[:, 1:2] - xy[:, :1]
            extra = xy[:, :1] - step * np.arange(1, round(1.45 * r))[None, :, None]
            b, g, red = cv.split(
                cv.remap(image, extra.astype("f"), None, cv.INTER_LINEAR).astype("f")
            )
            continuation = ((g > 170) & (red > b + 8)).mean(0) > 0.3
            points = np.concatenate((xy[:, supported], extra[:, continuation]), 1)
        else:
            points = xy[:, supported]
        points = np.rint(points).astype(np.int32).reshape(-1, 2)
        return (
            cv.fillConvexPoly(
                np.zeros(image.shape[:2], "uint8"), cv.convexHull(points), 1
            )
            > 0
        )
    return None


def periodic_extension(im, lines, r):
    """Measure faint repetitions continuing past a matched short template."""
    for line in lines:
        if line[0] < 0.95:
            continue
        p, q = np.asarray(line[2:]).reshape(2, 2) + r / 10
        length = np.linalg.norm(q - p)
        if length > 6 * r:
            continue
        u = (q - p) / length
        v = u[::-1] * [-1, 1]
        xy = (
            q
            + np.arange(6, 59)[None, :, None] * u
            + np.arange(-6, 7)[:, None, None] * v
        )
        z = cv.remap(im, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
        if z.std() > 25:
            continue
        f = np.abs(
            np.fft.rfft((z - z.mean(1, keepdims=True)) * np.hanning(z.shape[1]), 128)
        ).mean(0)
        power = f[20:36].max() / z.shape[1] / (z.std() + 1)
        yield power, q, u, v


def extension_mask(im, lines, r, limit):
    for power, q, u, v in periodic_extension(im, lines, r):
        if power <= limit:
            continue
        # Compare the contrast at the apparent tip to the reference shaft.
        offsets = np.arange(-2 * r, 3 * r)
        xy = q + offsets[None, :, None] * u + np.arange(-8, 9)[:, None, None] * v
        z = cv.remap(im, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
        low = cv.blur(z.std(0)[None], (9, 1))[0] < 25
        idx = np.flatnonzero(~low[: 2 * r])
        start = offsets[idx[-1]] if len(idx) else -r
        box = np.array(
            [
                q + a * u + b * v
                for a, b in [
                    (start, -r / 2),
                    (start, r / 2),
                    (2.3 * r, r / 2),
                    (2.3 * r, -r / 2),
                ]
            ]
        )
        return cv.fillConvexPoly(np.zeros_like(im), np.rint(box).astype(int), 1) > 0
    return None


def terminal_color(image, lines, r):
    """Measure loss of chromatic contrast on well-lit terminal sections."""
    for line in lines:
        p, q = np.asarray(line[2:]).reshape(2, 2) + r / 10
        length = np.linalg.norm(q - p)
        if length < 6 * r or line[0] < 1:
            continue
        u = (q - p) / length
        v = u[::-1] * [-1, 1]
        xy = (
            p
            + np.arange(round(1.75 * r), round(length) - 6)[None, :, None] * u
            + np.arange(-6, 7)[:, None, None] * v
        )
        b, g, red = cv.split(
            cv.remap(image, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
        )
        if g[:, -2 * r :].mean() < 100:
            continue
        # A long template can align to a shorter part. Require periodic
        # evidence at the tip before comparing its appearance.
        tip = g[:, -2 * r :]
        signal = (tip - tip.mean(1, keepdims=True)) * np.hanning(tip.shape[1])
        power = np.abs(np.fft.rfft(signal, 128)).mean(0)[18:35]
        if power.max() < tip.shape[1]:
            continue
        signal = 2 * g - red - b
        first = signal[:, : 2 * r].mean()
        last = signal[:, -2 * r :].mean()
        yield (first - last) / (max(0, last) + 1), q, u, v
