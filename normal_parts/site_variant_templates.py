"""Use recurring regions across appearance groups to predict the hidden scene."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import atlas, data, discovery
from .detector import box_mask


def common_boxes(group, images, labels):
    masks = []
    for im in images:
        _, regions, ids = group.regions(im)
        masks.append(np.isin(regions, ids))
    masks = np.stack(masks)
    common = np.all([masks[labels == k].mean(0) > 0.5 for k in np.unique(labels)], 0)
    scaled = cv.resize(
        common.astype("B"), images.shape[2:0:-1], interpolation=cv.INTER_NEAREST
    )
    stats = cv.connectedComponentsWithStats(scaled)[2][1:]
    return [
        tuple(map(int, row[:4]))
        for row in stats
        if row[4] >= group.low * scaled.size / common.size
    ]


def fit(scores, labels, seed, steps=250):
    """Infer a scene class separately from each part's match scores."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(scores, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, len(np.unique(labels)))
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            loss = nn.functional.cross_entropy(net(x + 0.02 * torch.randn_like(x)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def predict(model, scores):
    with torch.no_grad():
        return model(torch.tensor(scores, dtype=torch.float32)).argmax(1).numpy()


def averages(images, labels):
    return np.stack([images[labels == k].mean(0, dtype="f") for k in np.unique(labels)])


def scene(images, labels, components):
    avg = averages(images, labels)
    variation = avg.std(0).mean(2)
    mask = atlas.salient(np.sqrt(variation))
    stable = atlas.salient(variation)
    for a in components:
        stable &= ~box_mask(
            mask.shape, a.anchor, np.array(a.box[2:]) // 2 + a.displacement
        )
    return avg, mask, stable


def evidence(im, reference, stable):
    d = np.abs(reference[:, stable] - im[stable]).mean(-1)
    return np.exp(-d / 15).mean(1)


def component_support(a, images, labels):
    patches = np.stack(
        [atlas.patch(im, p, a.half) for im, p in zip(images, a.poses, strict=True)]
    )
    return atlas.salient(averages(patches, labels).std(0).mean(2))


def surface(im, avg, mode):
    return cv.blur(np.abs(im - avg[mode]).mean(2), (9, 9))


def residual_mask(im, avg, mode, threshold):
    error = surface(im, avg, mode)
    return (
        cv.morphologyEx(
            np.uint8(error > threshold), cv.MORPH_OPEN, np.ones((7, 7), "B")
        )
        > 0
    )


def options(
    im,
    shift,
    matches,
    components,
    context,
    mode,
    region,
    avg,
    threshold,
    area,
    *,
    frames=None,
    blend=None,
    deviation=None,
):
    base = np.zeros(region.shape, bool)
    visible = region.copy()
    conflicts = []
    for index, (a, (score, pt), expected) in enumerate(
        zip(components, matches, context, strict=True)
    ):
        half = np.array(a.box[2:]) // 2
        span = np.ceil(a.displacement).astype(int)
        normal = box_mask(base.shape, a.anchor, half + span)
        actual = box_mask(base.shape, pt, half)
        visible &= ~actual
        if score.max() < 0.7 * a.floor:
            refine = None if frames is None else frames[index]
            patch = None if refine is None else refine(im)
            base |= normal if patch is None else patch
        elif (
            frames is not None
            and frames[index] is not None
            and (offset := frames[index](im, pt)) is not None
        ):
            base |= offset
        elif (abs(pt - a.anchor) > 1.5 * span + 3).any():
            base |= normal | actual
        elif expected is not None:
            variants, local = expected
            conflicts.append((variants, pt, a.half, local))
    if base.any():
        return [data.translate(base.astype("B"), -np.array(shift)) > 0] * 4
    residual = residual_mask(im, avg, mode, threshold)
    if residual.sum() <= area:
        residual[:] = False
    extended = (
        blend(im, mode, matches, residual) if blend is not None else [residual] * 2
    )
    if deviation is not None and not residual.any():
        local_mask = deviation(im, mode, matches)
        if local_mask is not None:
            extended = [local_mask] * 2
    outputs = [residual]
    for k in range(3):
        compatible = all(variants[k] == mode for variants, _, _, _ in conflicts)
        mask = extended[k - 1].copy() if k and compatible else residual.copy()
        for variants, pt, half, local in conflicts:
            if variants[k] != mode:
                mask |= visible
                atlas.patch(mask, pt, half)[:] |= local
        outputs.append(mask)
    return [data.translate(m.astype("B"), -np.array(shift)) > 0 for m in outputs]


def compare(
    train,
    labels,
    components,
    val,
    test,
    val_matches,
    test_matches,
    *,
    scene_review=False,
):
    avg, region, stable = scene(train, labels, components)
    if not stable.any():
        return None
    modes = [
        np.stack([evidence(im, avg, stable) for im, _ in ims]).argmax(1)
        for ims in (val, test)
    ]
    calibration = np.stack(
        [surface(im, avg, k) for (im, _), k in zip(val, modes[0], strict=True)]
    )
    threshold = calibration.max(0) + 5
    area = max(
        residual_mask(im, avg, k, threshold).sum()
        for im, k in zip(train, labels, strict=True)
    )
    context = []
    for i, a in enumerate(components):
        models = [fit(a.conf, labels, s) for s in (42, 7)]
        x = np.stack([row[i][0] for row in val_matches])
        if min(np.mean(predict(net, x) == modes[0]) for net in models) < 0.9:
            context.append(None)
            continue
        x = np.stack([row[i][0] for row in test_matches])
        variants = np.stack([x.argmax(1), *[predict(net, x) for net in models]], 1)
        context.append((variants, component_support(a, train, labels)))
    if not any(item is not None for item in context):
        return None

    frames = blend = deviation = None
    if scene_review:
        from . import site_frame_pose, site_part_deviation, site_scene_blend

        deviation = site_part_deviation.fit(
            train, labels, components, val, modes[0], val_matches
        )

        frames = [
            site_frame_pose.fit(train, a, item[1]) if item is not None else None
            for a, item in zip(components, context, strict=True)
        ]
        blend = site_scene_blend.fit(
            train, labels, components, region, val, val_matches, modes[0]
        )

    def masks():
        for i, ((im, shift), row, k) in enumerate(
            zip(test, test_matches, modes[1], strict=True)
        ):
            expected = [None if z is None else (z[0][i], z[1]) for z in context]
            yield options(
                im,
                shift,
                row,
                components,
                expected,
                k,
                region,
                avg,
                threshold,
                area,
                frames=frames,
                blend=blend,
                deviation=deviation,
            )

    return [z is not None for z in context], masks()


def evaluate(images, group, *, scene_review=False):
    train, val, test = images
    labels = discovery.appearance_modes(train)
    if not labels.max():
        return None
    boxes = common_boxes(group, train, labels)
    if not boxes or len(boxes) != group.count:
        return None
    aligned, template, _ = data.register(train)
    features = np.stack([atlas.detail(im) for im in aligned])
    components = [atlas.Atlas(features, labels, box) for box in boxes]
    del features
    if any((a.displacement > np.array(a.box[2:]) * 0.5).any() for a in components):
        return None

    def scan(ims):
        views = []
        matches = []
        for im in ims:
            shift = data.pose(im, template)
            registered = data.translate(im, shift)
            views.append((registered, shift))
            feature = atlas.detail(registered)
            matches.append([a.match(feature) for a in components])
        return views, matches

    held, vm = scan(val)
    observed, tm = scan(test)
    return compare(
        aligned, labels, components, held, observed, vm, tm, scene_review=scene_review
    )
