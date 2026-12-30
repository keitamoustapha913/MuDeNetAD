"""Rank reflected observations of mobile objects using normal endpoint agreement."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense as dense

FLIPS = (None, 1, 0, -1)


def restore(grid, shape, code):
    result = grid.copy()
    if code in (1, -1):
        result[..., 0] = shape[1] - 1 - result[..., 0]
    if code in (0, -1):
        result[..., 1] = shape[0] - 1 - result[..., 1]
    return result


def describe(image, records):
    """Match the two strongest centers across views before comparing their axes."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    grids = np.stack(
        [
            restore(r[2][:2], gray.shape, code)
            for r, code in zip(records, FLIPS, strict=True)
        ]
    )
    scores = np.stack([r[0][:2] for r in records])
    lengths = np.stack([r[1][:2] for r in records])
    centers = grids[:, :, 24, 5]
    reverse = np.linalg.norm(centers - centers[0], axis=2).sum(1) > np.linalg.norm(
        centers[:, ::-1] - centers[0], axis=2
    ).sum(1)
    for a in (grids, scores, lengths):
        a[reverse] = a[reverse, ::-1]
    width = grids.shape[3]
    scale = np.linalg.norm(grids[:, :, 24, -1] - grids[:, :, 24, 0], axis=2)
    tips = grids[
        np.arange(len(records))[:, None], np.arange(2), 24, lengths.clip(0, width - 1)
    ]
    patches = (
        cv.remap(gray, grids.reshape(-1, width, 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(grids.shape[:-1])
        .astype("f")
        / 255
    )
    cols = np.arange(width)
    inside = (cols >= 12) & (cols < lengths[..., None])
    axis = patches[:, :, 20:29].mean(2)
    sides = (patches[:, :, :9] + patches[:, :, -9:]).mean(2) * 0.5

    def average(values, mask):
        return (values * mask).sum(2) / mask.sum(2).clip(1)

    def distances(points):
        d = np.linalg.norm(points[:, None] - points[None], axis=-1) / scale[:, None]
        return np.sort(d, axis=1)[:, 1:].transpose(0, 2, 1)

    features = np.stack(
        [
            scores,
            average(axis, inside),
            average(axis - sides, inside),
            average(
                axis, (cols >= lengths[..., None]) & (cols < lengths[..., None] + 10)
            ),
            axis[:, :, :12].mean(2),
        ],
        axis=2,
    )
    x = np.concatenate([features, distances(centers), distances(tips)], axis=2)
    return x, tips, grids, lengths, gray.shape


def targets(grids, tips, pairs):
    starts = grids[:, :, 24, 0]
    # Either end can be the starting point of a contour. Match the closest
    # one and use its opposite endpoint as the prediction target.
    endpoints = pairs.reshape(-1, 2)
    d = np.linalg.norm(starts[:, :, None] - endpoints, axis=3)
    end = endpoints[d.argmin(2) ^ 1]
    return np.linalg.norm(tips - end, axis=2)


def learn(x, errors, seed, steps=250):
    x = torch.tensor(np.stack(x), dtype=torch.float32)
    y = torch.tensor(np.stack(errors), dtype=torch.float32)
    mean = x.mean((0, 1, 2))
    std = x.std((0, 1, 2)).clamp_min(0.01)
    x = ((x - mean) / std).clamp(-5, 5)
    y = (y / y.median().clamp_min(1)).log1p()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.SiLU(), nn.Linear(16, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            z = net(x).squeeze(-1)
            loss = (z - y).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval(), mean, std


@torch.no_grad()
def select(data, records, model):
    x, tips, grids, lengths, shape = data
    net, mean, std = model
    cost = net(((torch.Tensor(x) - mean) / std).clamp(-5, 5)).squeeze(-1).numpy()
    typical = np.linalg.norm(tips[:, None] - tips[None], axis=3).sum(1)
    scores = np.median([r[0] for r in records], axis=0)
    # The third detection has no guaranteed counterpart across views.
    extra = np.argmin(abs(np.array([r[0][2] for r in records]) - scores[2]))
    out = []
    for index in (typical.argmin(0), cost.argmin(0)):
        _, ends, grid = records[extra]
        ends = ends.copy()
        grid = restore(grid, shape, FLIPS[extra])
        ends[:2] = lengths[index, np.arange(2)]
        grid[:2] = grids[index, np.arange(2)]
        out.append((scores, ends, grid))
    return out


def observe(image, model):
    return [
        dense.observe(image if code is None else cv.flip(image, code), model)
        for code in FLIPS
    ]


def fit(samples, seed):
    inputs = []
    errors = []
    for im, records, pairs in samples:
        x, tips, grids, _, _ = describe(im, records)
        inputs.append(x)
        errors.append(targets(grids, tips, pairs))
    return learn(inputs, errors, seed)


def collect(samples, model):
    groups = [[], []]
    for im, records in samples:
        options = select(describe(im, records), records, model)
        for group, (scores, ends, grid) in zip(groups, options, strict=True):
            group.append((scores, ends, grid[:3].astype("f")))
    return groups


def compare(detector, pairs, ranker, validation, test, net, shape, *, aligned=None):
    """Report unfiltered, majority and unanimous decisions for each selector."""
    from . import site_profile_completion as profiles

    counts = np.zeros(len(test), int)
    for k in range(len(FLIPS)):
        records = [row[k] for _, row in test]
        reference = [row[k] for _, row in validation]
        flags = profiles.masks(detector, pairs, reference, records, net, shape)
        counts += np.array([m is None or m[1].any() for m in flags])
    selections = []
    if aligned is None:
        aligned = collect(validation, ranker), collect(test, ranker)
    for reference, records in zip(*aligned, strict=True):
        selections.append(
            profiles.masks(detector, pairs, reference, records, net, shape)
        )
    for votes, *items in zip(counts, *selections, strict=True):
        yield [None if item is None else item[1] for item in items], votes


def combined(result, index, comparisons, shape, *, with_fallback=False, revisions=None):
    from . import site_template_completion as compact

    baseline = result[-1][:, index]
    choices = np.column_stack([baseline, np.ones_like(baseline)])
    existing = compact.masks((*result[:-1], choices), shape)
    for i, ((prior, region), (options, votes)) in enumerate(
        zip(existing, comparisons, strict=True)
    ):
        fallback = []
        if with_fallback:
            # Keep the independent elongated-part decision if a compact peak is rejected.
            fallback = [options[1] if votes > len(FLIPS) // 2 else np.zeros_like(prior)]
        if prior.any():
            yield [prior] * 6 + fallback
            continue
        masks = []
        for item in options:
            warning = region if item is None else item
            masks.extend(
                [
                    warning,
                    warning if votes > len(FLIPS) // 2 else prior,
                    warning if votes == len(FLIPS) else prior,
                ]
            )
        if revisions is not None and i in revisions and votes >= len(FLIPS) // 2:
            masks[4] = revisions[i]
        yield masks + fallback


def evaluate(
    detector,
    pairs,
    selected,
    val,
    test,
    net,
    seed,
    shape,
    result,
    index,
    *,
    with_fallback=False,
    span_review=False,
    blend_indices=None,
    attachment_identity=False,
    profile_inventory=False,
    pair_support=False,
    profile_direction=False,
    profile_interference=False,
    joint_profiles=False,
    visibility=None,
    profile_erasure=False,
    profile_texture=False,
    photo_training=None,
    endpoint_search=False,
    endpoint_circle=False,
):
    ranker = fit(
        (
            (im, observe(im, detector), pair)
            for im, pair in zip(selected, pairs, strict=True)
        ),
        seed,
    )

    def scans(images):
        return [(im, observe(im, detector)) for im in images]

    validation, records = scans(val), scans(test)
    aligned = collect(validation, ranker), collect(records, ranker)
    comparisons = compare(
        detector, pairs, ranker, validation, records, net, shape, aligned=aligned
    )
    revisions = None
    if profile_interference:
        from . import site_profile_interference

        revisions = site_profile_interference.reconsider(
            detector,
            pairs,
            aligned[0][1],
            aligned[1][1],
            test,
            result,
            net,
            shape,
        )
    groups = combined(
        result,
        index,
        comparisons,
        shape,
        with_fallback=with_fallback,
        revisions=revisions,
    )
    if not span_review:
        return groups
    from . import site_span_review

    review = site_span_review.train_review(
        selected,
        pairs,
        detector,
        val,
        aligned[0][1],
        result,
        seed,
        blend_indices=blend_indices,
        profile_inventory=profile_inventory,
    )

    attachment = None
    if attachment_identity:
        from . import site_attachment_identity

        attachment = site_attachment_identity.train_review(
            selected, pairs, detector, seed
        )

    verify = None
    if pair_support:
        from . import site_pair_support

        verify = site_pair_support.fit(
            selected, pairs, detector, val, aligned[0][1], result
        )

    direction = None
    if profile_direction and review is not None:
        from . import site_profile_direction

        scale = detector[3]
        spans = np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2)
        expected = np.rint(np.median(spans, axis=0) / scale * 10 - 1.5).astype(int)
        third = max(rec[0][2] for rec in aligned[0][1])
        direction = site_profile_direction.direction(selected, pairs, scale, seed)

    endpoint = None
    if (endpoint_search or endpoint_circle) and direction is not None:
        from . import site_endpoint_search

        endpoint = site_endpoint_search.fit(
            selected, pairs, scale, expected, seed, distant_negatives=endpoint_circle
        )
        endpoint_review = site_endpoint_search.review
        if endpoint_circle:
            from . import site_endpoint_circle

            endpoint_review = site_endpoint_circle.calibrated(aligned[0][1], expected)

    single = None
    if visibility is not None and profile_texture:
        from . import site_profile_texture

        single = site_profile_texture.fit(
            selected,
            pairs,
            blend_indices,
            val,
            aligned[0][1],
            result,
            detector[3],
            visibility,
            seed,
            photo_training=photo_training,
        )
    elif visibility is not None:
        from . import site_single_profile

        missing = None
        if profile_erasure:
            from . import site_profile_erasure

            missing = site_profile_erasure.fit(
                selected, pairs, detector[3], visibility, aligned[0][1], seed
            )
        if not profile_erasure or missing is not None:
            single = site_single_profile.fit(
                val, aligned[0][1], result, detector[3], visibility, missing=missing
            )

    def verified():
        for i, group in enumerate(groups):
            if single is not None and not result[-1][i, index]:
                region = single(i, test[i], aligned[1][1][i])
                if region is not None:
                    group[4] = region
            mask = group[4]
            if review is not None and not result[-1][i, index]:
                mask = review(i, test[i], aligned[1][1][i], mask)
            if pair_support:
                # Only reconsider unresolved warnings. Keep specialized replacements.
                confirmed = (
                    verify is not None
                    and mask is group[4]
                    and mask.any()
                    and not result[-1][i, index]
                    and verify(i, test[i], aligned[1][1][i])
                )
                group = [*group, confirmed]
                if (
                    direction is not None
                    and not confirmed
                    and mask is group[4]
                    and mask.any()
                    and not result[-1][i, index]
                    and aligned[1][1][i][0][2] <= third
                ):
                    replacement = site_profile_direction.redirect(
                        test[i], aligned[1][1][i], detector, direction, expected
                    )
                    if replacement is None and endpoint is not None:
                        replacement = endpoint_review(
                            test[i],
                            aligned[1][1][i],
                            detector,
                            direction,
                            endpoint,
                            expected,
                        )
                    if replacement is not None:
                        mask = replacement
            joint = None
            if (
                joint_profiles
                and direction is not None
                and not result[-1][i, index]
                and aligned[1][1][i][0][2] > third
            ):
                from . import site_joint_profiles

                joint = site_joint_profiles.propose(
                    records, i, shape, expected, detector
                )
            if attachment_identity:
                extra = (
                    attachment(test[i], aligned[1][1][i])
                    if attachment is not None
                    else None
                )
                row = [*group, mask, extra]
            else:
                row = [*group, mask]
            if joint_profiles:
                row.append(joint)
            yield row

    return verified()
