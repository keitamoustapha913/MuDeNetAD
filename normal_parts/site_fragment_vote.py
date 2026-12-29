"""Find partially visible parts using the typical directed edges in healthy crops."""

import cv2 as cv
import numpy as np


def directions(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1)
    scale = cv.magnitude(dx, dy).clip(100)
    return dx / scale, dy / scale


def learn_kernel(images, rows, k, side):
    """Average directions aligned on healthy centers, suppressing inconsistent edges."""
    bank = []
    for im, row in zip(images, rows, strict=True):
        dx, dy = directions(im)
        for _, x, y in row[:k]:
            bank.append(
                [
                    cv.getRectSubPix(z, (side, side), (float(x), float(y)))
                    for z in (dx, dy)
                ]
            )
    kernel = np.mean(bank, axis=0)
    return kernel / np.square(kernel).sum().clip(1e-6)


def peak(image, kernel, known, boundary):
    votes = sum(
        cv.filter2D(x, -1, w) for x, w in zip(directions(image), kernel, strict=True)
    )
    for p in known:
        cv.circle(votes, tuple(np.rint(p).astype(int)), kernel.shape[-1] // 2, 0.0, -1)
    votes[~boundary] = 0
    _, value, _, point = cv.minMaxLoc(votes)
    return value, np.array(point)


def openings(image, model):
    """Consider every local distance maximum in the discovered enclosure."""
    r = model.population.radius
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    grad = cv.magnitude(
        cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    )
    d = cv.distanceTransform(np.uint8(grad < 55), cv.DIST_L2, 5)
    y, x = np.where(
        (d == cv.dilate(d, np.ones((r, r), "B")))
        & (d >= r)
        & (d < r * 3.5)
        & model.boundary
    )
    return np.column_stack((d[y, x], x, y))


def sizes(image, model, scale):
    from .site_ring_scale import edgestats, holepred, radialmap

    centers = openings(image, model)
    if not len(centers):
        return None
    profiles = radialmap(image, centers, 2 * model.population.radius)
    strength, inner = edgestats(profiles)
    ok = strength >= scale.strength
    if not ok.any():
        return None
    return centers[ok, 1:], profiles[ok], inner[ok], holepred(scale.net, profiles[ok])


def size_limits(validation, model, scale):
    limits = np.zeros(2)
    for image in validation:
        data = sizes(image, model, scale)
        if data is not None:
            limits = np.maximum(limits, [data[2].max(), data[3].max()])
    # Without a credible validation center we cannot calibrate expansion.
    return limits if limits[0] > 0 else np.full(2, np.inf)


def larger(image, model, scale, limits):
    from .site_ring_scale import outline

    data = sizes(image, model, scale)
    if data is None:
        return None, None, None
    xy, profiles, inner, scores = data
    result = []
    for keep, rank in (
        (scores > limits[1], scores),
        (inner > limits[0], inner),
        ((scores > limits[1]) & (inner > limits[0]), scores),
    ):
        if not keep.any():
            result.append(None)
            continue
        j = np.argmax(np.where(keep, rank, -np.inf))
        result.append(
            outline(
                image.shape[:2],
                xy[j],
                profiles[j],
                inner[j],
                2 * model.population.radius,
            )
        )
    return result


def locate(im, row, model, arc, kernel):
    from scipy.special import expit

    from .site_arc_gap import polar, predict_angles
    from .site_arc_search import evidence

    known = row[row[:, 0] > model.population.cutoff, 1:]
    value, point = peak(im, kernel, known, model.boundary)
    patch = polar(im, point[None], len(model.pattern))[None]
    logits = predict_angles(arc.net, patch)[0, 0]
    return (value * float(expit(logits.max())), point, logits), evidence(
        im, known, model, arc
    )


METHODS = (
    "edge_template",
    "edge_vote",
    "endpoints",
    "ranked_scale",
    "wide_network",
    "wide_radius",
    "wide_joint",
    "integrated",
)


def search_limits(validation, rows, model, arc, kernel):
    return np.max(
        [
            [item[0] for item in locate(im, row, model, arc, kernel)]
            for im, row in zip(validation, rows, strict=True)
        ],
        axis=0,
    )


def endpoint_mask(bare, span, boundary, image):
    from .site_bare_ends import outline

    score, pair = bare.match(span, image)
    if score <= bare.limit:
        return None
    x, y = np.rint(pair.mean(0)).astype(int)
    if not (
        0 <= x < boundary.shape[1] and 0 <= y < boundary.shape[0] and boundary[y, x]
    ):
        return None
    return outline(boundary.shape, pair, span.dense[3], bare.width)


def entry(row, target, mask):
    if mask is None or not mask.any():
        return row
    return (*row[:2], mask.sum(), row[3], (mask & target).sum())


def compare(model, images, groups, prior, truth, arc, span, core, bare, scale):
    from .site_arc_gap import outline

    train, val, test = images
    side = len(model.pattern)
    k = model.population.count
    if arc is not None:
        kernel = learn_kernel(train[::4], groups[0][0][::4], k, side)
        limits = search_limits(val, groups[1][0], model, arc, kernel)
    if scale is not None:
        calibration = size_limits(val, model, scale)
    result = {name: [] for name in METHODS}
    for im, candidates, row, target in zip(
        test, groups[2][0], prior, truth, strict=True
    ):
        broad = row[2] > side**2 * len(candidates)
        changed = [row, row]
        if (
            broad
            and arc is not None
            and (candidates[:, 0] > model.population.cutoff).sum() < k
        ):
            for j, (value, point, logits) in enumerate(
                locate(im, candidates, model, arc, kernel)
            ):
                if value > limits[j]:
                    changed[j] = entry(
                        row, target, outline(im.shape[:2], point, logits, arc.radii)
                    )
        for name, record in zip(METHODS[:2], changed, strict=True):
            result[name].append(record)
        revised = changed[1]
        if broad and revised is row:
            if core is not None:
                mask = core.predict(model, im, model.boundary)
                if mask is not model.boundary:
                    revised = entry(row, target, mask)
            if bare is not None and revised is row:
                revised = entry(
                    row, target, endpoint_mask(bare, span, model.boundary, im)
                )
        result["endpoints"].append(revised)
        if scale is None:
            options = [None] * 4
        else:
            ranked = scale.options(im, np.zeros_like(model.boundary))[1]
            options = [ranked, *larger(im, model, scale, calibration)]
        for name, mask in zip(METHODS[3:-1], options, strict=True):
            result[name].append(entry(revised, target, mask))
    result["integrated"] = integrated_gap(
        model, images, groups, result["wide_joint"], truth, arc
    )
    return result


def evaluate(model, images, groups, prior, truth, arc, span, seed):
    from .site_bare_ends import BareEnds
    from .site_compact_core import Interior
    from .site_mobile_material import crops
    from .site_ring_scale import RingScale

    train, val, _ = images
    core = Interior.fit(
        crops(train, groups[0][0], model.pattern),
        crops(val, groups[1][0], model.pattern),
        model.population.count,
        seed,
    )
    bare = BareEnds.learn(span, train, val, seed)
    scale = RingScale.from_population(model.population, train, val, seed)
    return compare(model, images, groups, prior, truth, arc, span, core, bare, scale)


def integrated_gap(model, images, groups, prior, truth, arc):
    """Review remaining broad warnings on unusually weak compact detections."""
    from scipy.special import expit

    from .site_arc_gap import measures, outline, polar

    if arc is None:
        return prior
    k = model.population.count
    cutoff = model.population.cutoff
    side = len(model.pattern)
    typical = np.median(groups[0][0][:, k - 1, 0])

    def measure(ims, rows):
        samples = np.stack(
            [polar(im, row[:k, 1:], side) for im, row in zip(ims, rows, strict=True)]
        )
        logits, values = measures(arc.net, samples)
        return logits, expit(logits).sum(-1) * values[:, :, 1]

    _, val = measure(images[1], groups[1][0])
    limit = val[groups[1][0][:, :k, 0] > cutoff].max()
    result = list(prior)
    for i, (row, points, image, target) in enumerate(
        zip(prior, groups[2][0], images[2], truth, strict=True)
    ):
        if row[2] <= len(points) * side**2:
            continue
        score = points[:k, 0]
        weak = (score > cutoff) & (score < typical)
        if not weak.any():
            continue
        logits, value = measure([image], [points])
        j = int(np.where(weak, value[0], -np.inf).argmax())
        if value[0, j] > limit:
            result[i] = entry(
                row,
                target,
                outline(image.shape[:2], points[j, 1:], logits[0, j], arc.radii),
            )
    return result
