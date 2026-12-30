"""Learn whether a missing-part warning should cover the mobile inventory."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_contrast_inventory as ci
from . import site_length_masks as lm
from .site_set_completion_check import report


def erased(images, data):
    ids, labels = data[:2]
    selected = []
    for i, mask in zip(ids, labels, strict=True):
        hole = cv.dilate(np.uint8(mask == 1 + len(selected) % 2), np.ones((7, 7), "B"))
        selected.append(cv.inpaint(images[i], hole, 3, cv.INPAINT_TELEA))
    return selected


def stats(field):
    p = field.sum(0)
    mask = np.uint8(p > 0.5)
    y, x = np.where(mask)
    sizes = cv.connectedComponentsWithStats(mask)[2][1:, cv.CC_STAT_AREA]
    if len(x) < 2:
        return np.zeros(13, "f")
    points = np.column_stack([x, y]).astype("f")
    center, axes = cv.PCACompute(points, mean=None)
    u, v = ((points - center) @ axes.T).T
    spans = np.diff(np.quantile([u, v], [0.025, 0.975], axis=1), axis=0)[0]
    dist = cv.distanceTransform(mask, cv.DIST_L2, 5)[y, x]
    return np.array(
        [
            p.sum(),
            len(x),
            p[y, x].mean(),
            field[0].sum() / max(p.sum(), 1),
            sizes.max() / len(x),
            u.std(),
            v.std(),
            *spans,
            len(x) / max(spans.prod(), 1),
            *np.quantile(dist, [0.5, 0.9, 1]),
        ],
        "f",
    )


def features_scores(fields):
    return np.stack([stats(f) for f in fields])


def fit_missing(x, y, seed, steps=250):
    data = torch.from_numpy(np.concatenate([x, y]))
    avg = data.mean(0)
    std = data.std(0).clip(min=0.0001)
    data = ((data - avg) / std).clip(-5, 5)
    labels = torch.arange(len(data)) >= len(x)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(data.size(1), 24), nn.SiLU(), nn.Linear(24, 1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(steps):
        ids = torch.randint(len(data), (64,))
        loss = F.binary_cross_entropy_with_logits(
            net(data[ids]).flatten(), labels[ids].float()
        )
        optim.zero_grad()
        loss.backward()
        optim.step()

    def score(arr):
        with torch.no_grad():
            return (
                net(((torch.from_numpy(arr) - avg) / std).clip(-5, 5)).flatten().numpy()
            )

    return score


def shorten(images, data):
    ids, labels = data[:2]
    selected = []
    rng = np.random.default_rng(42)
    for i, mask in zip(ids, labels, strict=True):
        hole = np.zeros_like(mask)
        for part in [1, 2] if len(selected) % 3 == 0 else [1 + len(selected) % 2]:
            points = np.column_stack(np.where(mask == part))
            center, axes = cv.PCACompute(points.astype("f"), mean=None)
            axis = (points - center) @ axes[0] * rng.choice([-1, 1])
            keep = points[axis > np.quantile(axis, rng.uniform(0.5, 0.85))]
            hole[tuple(keep.T)] = 1
        selected.append(
            cv.inpaint(
                images[i], cv.dilate(hole, np.ones((7, 7), "B")), 3, cv.INPAINT_TELEA
            )
        )
    return selected


def borders(im, region):
    x, y, w, h = cv.boundingRect(region.astype("B"))

    pts = []
    for rot, start, stop, lo, hi in [
        (im, x, x + w, y, y + h),
        (im.T, y, y + h, x, x + w),
    ]:
        part = rot[lo // 2 : hi // 2]
        gradient = np.abs(cv.Sobel(part, cv.CV_32F, 1, 0))
        votes = np.mean(np.minimum(gradient, 100), 0)
        for a, b in [(start, stop), (stop, start)]:
            pos = a / 2
            margin = abs(b - a) / 12
            distance = np.abs(np.arange(len(votes)) - pos)
            score = votes * np.exp(-0.5 * (distance / margin) ** 2)
            pts.append(int(score.argmax()) * 2)
    l, r, u, d = pts
    if not (l < x + w / 2 < r and u < y + h / 2 < d):
        return region
    out = np.zeros_like(region)
    out[u:d, l:r] = 1
    return out


def decisions(cache, short, seed):
    a, b, v, t = cache
    out = []
    with torch.random.fork_rng(devices=[]):
        for x in (a, np.vstack([a, short])):
            score = fit_missing(x, b, seed)
            limit = max(0, score(v).max())
            out.append(score(t) > limit)
    return np.column_stack(out)


def variants(base, region, local, prior, flags, im):
    """Keep compact warnings. Compare the learned decisions and boundary choices."""
    edge = borders(im, region)
    old = base if base.any() else prior
    fixed = []
    for flag in flags:
        fixed.append(base if base.any() else region if flag else local)

    def refine(mask):
        return edge if np.array_equal(mask, region) else mask

    return old, *fixed, refine(old), refine(fixed[-1])


def predictions(base, region, valid, test, flags, images, review=None):
    """Emit masks in input order without access to annotations or test labels."""
    for i, (b, (local, _, prior), f, im) in enumerate(
        zip(base, lm.alarms(valid, test, region), flags, images, strict=True)
    ):
        options = variants(b, region, local, prior, f, im)
        if review is not None:
            options = review(i, options[-1], np.array_equal(b, region))
        yield options


def audit(base, region, valid, test, flags, images, paths, root, review=None):
    rows = []
    masks = predictions(base, region, valid, test, flags, images, review)
    for predictions_for_image, p in zip(masks, paths, strict=True):
        mask = (
            np.zeros_like(region)
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, region.shape)
        )
        rows.append(
            [
                [pred.sum(), mask.sum(), (mask & pred).sum()]
                for pred in predictions_for_image
            ]
        )
    return np.array(rows)


def evaluate(
    root,
    *,
    damage=False,
    identity=False,
    masks_only=False,
    spectral=None,
    length_evidence=None,
    length_context=None,
    surplus_evidence=None,
):
    identity = (
        identity
        or spectral is not None
        or length_evidence is not None
        or length_context is not None
        or surplus_evidence is not None
    )
    damage = damage or identity
    train, val = (
        [ci.small(p) for p in sorted(root.glob(pattern))]
        for pattern in ("train/good/*.png", "validation/good/*.png")
    )
    params = lm.find_modes(train)
    print(root.name, params, flush=True)
    if params[0] <= 0.5:
        return
    data = lm.prep(train, params)
    model = ci.discover(train)
    if model is None or model[-1] <= 0:
        return
    paths = sorted(root.glob("test/*/*.png"))
    test = [ci.small(p) for p in paths]
    groups = ([train[i] for i in data[0]], erased(train, data), shorten(train, data))
    final = {}
    for seed in [42, 7]:
        baseline = lm.compact(train, val, test, seed, model, with_evidence=damage)
        if baseline is None:
            continue
        with torch.random.fork_rng(devices=[]):
            net = lm.train_full(train, data, seed)
        valid = lm.predict(net, val)
        fields = lm.predict(net, test)
        clean, removed, short = [
            features_scores(lm.predict(net, group)) for group in groups
        ]
        flags = decisions(
            (clean, removed, features_scores(valid), features_scores(fields)),
            short,
            seed,
        )
        review = None
        if damage:
            from .site_inventory_damage import review as fit_review

            review = fit_review(seed, model, baseline[2])
        if identity:
            from .site_pair_identity import review as pair_review
            from .site_pair_identity import validate_pairs

            clean_fields = lm.predict(net, groups[0])
            selected = [(i, lm.label(im, *params[1:])) for i, im in enumerate(val)]
            clear = [(i, m) for i, m in selected if m is not None]
            if len(clear) >= 2:
                indices, masks = zip(*clear, strict=True)
                diagnostics = validate_pairs(
                    groups[0],
                    data[1],
                    clean_fields,
                    params[2],
                    seed,
                    [val[i] for i in indices],
                    valid[list(indices)],
                    masks,
                )
                print(
                    "Validation pairs (total, intact, short swaps, long swaps)",
                    diagnostics,
                )
            alignment = (
                [] if spectral is not None or length_context is not None else None
            )
            review = pair_review(
                review,
                groups[0],
                data[1],
                clean_fields,
                test,
                fields,
                params[2],
                seed,
                alignment=alignment,
            )
        if masks_only:
            options = predictions(*baseline[:2], valid, fields, flags, test, review)
            final[seed] = np.stack([masks[-1] for masks in options])
            if surplus_evidence is not None:
                surplus_evidence[seed] = baseline[2][4] > 0, baseline[0].sum((1, 2))
            if length_evidence is not None:
                # A nonzero area identifies an unmodified local length alarm.
                areas = np.array(
                    [
                        local.sum()
                        if local.any() and np.array_equal(local, current)
                        else 0
                        for (local, _, _), current in zip(
                            lm.alarms(valid, fields, baseline[1]),
                            final[seed],
                            strict=True,
                        )
                    ]
                )
                length_evidence[seed] = model, baseline[2][3], areas
            if length_context is not None:
                length_context[seed] = (
                    data,
                    params[2],
                    valid,
                    baseline[2][:3],
                    alignment[1],
                )
            if spectral is not None:
                from . import site_spectrum

                spectral[seed] = site_spectrum.review(
                    root,
                    data,
                    paths,
                    seed,
                    baseline,
                    model,
                    final[seed],
                    alignment,
                    params[2],
                    test,
                )
            continue
        results = audit(*baseline[:2], valid, fields, flags, test, paths, root, review)
        final[seed] = results[:, -1]
        categories = [p.parent.name for p in paths]
        report(f"{root.name} {seed}", results, categories)
        if damage:
            from .site_inventory_damage import coverage_limit

            print(
                "empty structural photos, missed pixels, Dice ceiling (%)",
                coverage_limit(results, categories),
                flush=True,
            )
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--damage", action="store_true", help="Review broad compact inventory warnings"
    )
    parser.add_argument(
        "--identity",
        action="store_true",
        help="Review empty inventory masks using learned complementary pairs",
    )
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    args = parser.parse_args()
    for root in args.roots:
        evaluate(root, damage=args.damage, identity=args.identity)
