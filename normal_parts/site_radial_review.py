"""Look for unusual scales and edge textures around learned compact parts."""

import cv2 as cv
import numpy as np

from .site_partial_component import candidates

METHODS = (
    "enclosed",
    "scale_only",
    "direction_only",
    "paired_scale",
    "template_band",
    "measured_band",
    "adaptive_band",
)


def radial(gray, x, y, radius):
    a = np.arange(128) * 2 * np.pi / 128
    offsets = (
        np.linspace(0, radius, 28)[:, None, None]
        * np.stack([np.cos(a), np.sin(a)], 1)[None, :, :]
    )
    return cv.remap(gray, ([x, y] + offsets).astype("f"), None, cv.INTER_LINEAR).astype(
        "f"
    )


def spectrum(gray, points, radius):
    # Discard the center and outer margin, then average over radii.
    views = np.stack([radial(gray, x, y, radius)[5:25] for _, x, y in points])
    return np.log1p(abs(np.fft.rfft(views, axis=2))[:, :, 1:33].mean(1))


def unusual(x, mean):
    return np.sort(x - mean, axis=-1)[..., -4:].mean(-1)


def search(gray, points, model):
    return scale_search(
        gray, points, model.pattern, model.boundary, 3 * model.population.radius
    )


def scale_search(gray, points, template, boundary, unit):
    half = len(template) // 2
    step = max(1, round(unit / 7))
    allowed = boundary.astype("B").copy()
    for _, x, y in points:
        cv.circle(allowed, (int(x), int(y)), half, 0, -1)
    profile = radial(template, half, half, half).mean(1)
    profile = (profile - profile.mean()) / max(profile.std(), 1e-6)
    rows = []
    for offset in (-3, -2, 2, 3):
        r = unit + offset * step
        if r < 1 or 2 * r >= min(gray.shape):
            continue
        pattern = cv.resize(template, (2 * r + 1,) * 2)
        field = cv.matchTemplate(gray, pattern, cv.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv.minMaxLoc(field, mask=allowed[r:-r, r:-r])
        x += r
        y += r
        view = radial(gray, x, y, r)
        corr = ((view - view.mean(0)) * profile[:, None]).mean(0) / view.std(0).clip(5)
        rows.append((score, corr.mean(), x, y, r))
    return np.array(rows).reshape(-1, 5)


def calibrate(model, train, val):
    count = model.population.count
    radius = 3 * model.population.radius

    def collect(images, validation):
        rows = candidates(model, images)[0]
        codes = []
        peaks = []
        for im, p in zip(images, rows, strict=True):
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            codes.append(spectrum(gray, p[:count], radius))
            if validation:
                peaks.append(search(gray, p[:count], model))
        return np.vstack(codes), peaks

    x, _ = collect(train, False)
    y, peaks = collect(val, True)
    mean = x.mean(0)
    threshold = unusual(np.vstack([x, y]), mean).max()
    peaks = np.stack(peaks)
    if not peaks.shape[1]:
        return None
    return mean, threshold, peaks[:, :, 0].max(0), peaks[:, :, 1].max()


def band(shape, x, y, radius, profile, *, adaptive=False):
    """Fill the contiguous bright band around the strongest radial response."""
    peak = profile.argmax()
    base = np.median(profile[: len(profile) // 5])
    if profile[peak] <= base:
        return None
    if adaptive:
        _, binary = cv.threshold(profile.astype("B"), 0, 1, cv.THRESH_OTSU)
        high = binary.ravel().astype(bool)
    else:
        high = profile > (base + profile[peak]) / 2
    low = np.flatnonzero(~high[:peak])
    stop = np.flatnonzero(~high[peak:])
    if not len(low) or not len(stop):
        return None
    scale = radius / (len(profile) - 1)
    a = (low[-1] + 0.5) * scale
    b = (peak + stop[0] - 0.5) * scale
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    dist = (xx - x) ** 2 + (yy - y) ** 2
    return (dist >= a * a) & (dist <= b * b)


def predict(image, points, model, limits, area, inventory_area):
    mean, threshold, appearance, agreement = limits
    count = model.population.count
    active = points[points[:, 0] > model.population.cutoff]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    radius = 3 * model.population.radius
    half = len(model.pattern) // 2
    reference = radial(model.pattern, half, half, half).mean(1)
    changes = {}
    if len(active) > count and area == inventory_area and area > 0:
        score = unusual(spectrum(gray, active, radius), mean)
        if score.max() <= threshold:
            return changes
        _, x, y = active[score.argmax()]
    elif len(active) == count:
        peaks = search(gray, active, model)
        a = peaks[:, 0] > appearance
        b = peaks[:, 1] > agreement
        for key, valid in (
            ("scale_only", a),
            ("direction_only", b),
        ):
            if not valid.any():
                continue
            _, _, x, y, r = peaks[np.where(valid, peaks[:, 0], -1).argmax()]
            changes[key] = band(gray.shape, x, y, r, reference)
        if not (a & b).any():
            return changes
        _, _, x, y, radius = peaks[np.where(a & b, peaks[:, 0], -1).argmax()]
        changes["paired_scale"] = band(gray.shape, x, y, radius, reference)
    else:
        return changes
    template = band(gray.shape, x, y, radius, reference)
    if template is not None:
        changes["template_band"] = template
        profile = radial(gray, x, y, radius).mean(1)
        measured = band(gray.shape, x, y, radius, profile)
        adapted = band(gray.shape, x, y, radius, profile, adaptive=True)
        changes["adaptive_band"] = template if adapted is None else adapted
        changes["measured_band"] = template if measured is None else measured
    return changes


def extend(root, previous, inventory, origins, captures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["enclosed"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not captures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for s, (_, _, _, points) in captures.items():
        model = inventory[s][0]
        limits = calibrate(model, train, val)
        if limits is None:
            continue
        for i, (path, row, p) in enumerate(
            zip(paths, result[s]["enclosed"], points, strict=True)
        ):
            image = read(path)
            changes = predict(image, p, model, limits, row[2], origins[s][0][i][2])
            if not changes:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in changes.items():
                if mask is not None and mask.any():
                    result[s][key][i] = (
                        *row[:2],
                        mask.sum(),
                        row[3],
                        (mask & target).sum(),
                    )
    return result
