"""Audit exchanged descriptors and predictions on whole test photographs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import relationship_selection as selection
from . import role_histogram_pairs as pairs
from .area_landmarks import learn_landmarks, thumbnail
from .data import load_normals, read
from .landmark_targets import correspondence
from .live_inventory import pair_detector
from .logical_scan_check import count


def examples(n, rng, relative, related=True):
    labels = rng.integers(3, size=n)
    partner = labels if related else rng.integers(3, size=n)

    def hist(ids):
        z = np.zeros((n, 64), "f")
        z[np.arange(n), ids] = np.sqrt(relative)
        z[np.arange(n), rng.integers(3, 10, n)] = np.sqrt(1 - relative)
        return z

    return np.stack(
        [hist(labels), hist(rng.integers(3, size=n)), hist(partner)], axis=1
    )


def synthetic(seed, fraction, related, peer):
    rng = np.random.default_rng(seed)

    def sample(n):
        # Moving the partner into a local role leaves an unrelated context.
        data = examples(n, rng, fraction, related)
        return data[:, [0, 2, 1]] if peer else data

    train, valid, test = sample(360), sample(60), sample(180)
    net = pairs.fit(train, seed)
    gains = pairs.gains(train, valid, net)
    old = [(int(i), 2) for i in pairs.roles(gains)]
    records = selection.evaluate(gains, net(valid), valid, seed)
    links = selection.select(records)
    flipped = test.copy()
    flipped[:, 0, :3] = np.roll(flipped[:, 0, :3], 1, axis=1)
    limits = pairs.losses(net, valid)

    def alarms(q, chosen):
        loss = pairs.losses(net, q)
        result = np.zeros(len(q), bool)
        for i, j in chosen:
            result |= pairs.alarms(train, valid, q, i, limits, loss, j)[:, 1]
        return int(result.sum())

    return {
        "links": links,
        "old": old,
        "original": [alarms(test, c) for c in (old, links)],
        "changed": [alarms(flipped, c) for c in (old, links)],
    }


def inspect(root, seed, x, v, net, center, radius, det, images, held):
    gain = pairs.gains(x, v, net)
    original = [(int(i), len(gain) - 1) for i in pairs.roles(gain)]
    data = selection.evaluate(gain, net(v), v, seed)
    links = selection.select(data)
    result = {
        "previous": original,
        "links": links,
        "controls": {f"{i}-{j}": row for (i, j), row in data.items()},
        "warnings": {},
    }
    if not links and not original:
        return result
    modes = [
        pair_detector(det, center, radius, images, held, x, v, net, choice)
        for choice in [original, links]
    ]
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        masks = [fn(image) if fn else np.zeros(image.shape[:2], bool) for fn in modes]
        if not any(m.any() for m in masks):
            continue
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros_like(masks[0])
        )
        result["warnings"][group + "/" + path.stem] = [count(m, truth) for m in masks]
    return result


def measure(root, seed):
    train, valid = [load_normals(root / g / "good") for g in ("train", "validation")]
    return inspect(root, seed, *prepare(train, valid, seed))


def prepare(train, valid, seed):
    detector = learn_landmarks(train, seed, refine=True)
    radius = float(getattr(detector, "radius", 3))
    points = np.stack([detector.locate(im)[0][:-1] for im in train])
    center = correspondence(points).mean(0)
    images, held = [
        np.stack([thumbnail(im) for im in group]) for group in (train, valid)
    ]
    x = pairs.features(images, points, radius, center)
    v = pairs.features(
        held, np.stack([detector.locate(im)[0][:-1] for im in valid]), radius, center
    )
    net = pairs.fit(x, seed)
    return x, v, net, center, radius, detector, images, held


def simulated(seed, rotated=False):
    rng = np.random.default_rng(814)

    def draw(conflict=False):
        im = np.full((320, 640, 3), 80, "B")
        truth = np.zeros(im.shape[:2], "B")
        label = rng.integers(3)
        for j in range(2):
            point = (int(rng.integers(120, 201)) + 320 * j, int(rng.integers(120, 201)))
            color = np.full(3, 30)
            color[(label + j * int(conflict)) % 3] = 240
            cv.circle(im, point, 54, tuple(map(int, color)), -1)
            if conflict:
                cv.circle(truth, point, 54, 1, -1)
        if rotated:
            im, truth = np.rot90(im).copy(), np.rot90(truth).copy()
        return im, truth > 0

    train = np.stack([draw()[0] for _ in range(160)])
    valid = np.stack([draw()[0] for _ in range(60)])
    x, v, net, center, radius, detector, images, held = prepare(train, valid, seed)
    g = pairs.gains(x, v, net)
    selected = selection.select(selection.evaluate(g, net(v), v, seed))
    old = [(int(i), len(g) - 1) for i in pairs.roles(g)]
    result = {"parts": len(center), "radius": radius, "old": old, "links": selected}
    test = [draw(j >= 60) for j in range(120)]
    for key, links in [("previous", old), ("selected", selected)]:
        check = pair_detector(detector, center, radius, images, held, x, v, net, links)
        records = [
            count(check(im) if check else np.zeros_like(truth), truth)
            for im, truth in test
        ]
        result[key] = [
            sum(p > 0 for n, h, p in records if not n),
            sum(h > 0 for _, h, _ in records),
            float(np.mean([200 * h / (n + p) for n, h, p in records if n])),
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="*", type=Path)
    parser.add_argument("--simulated-images", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if args.simulated_images:
        for rotated in [False, True]:
            print(rotated, simulated(args.seed, rotated), flush=True)
    elif args.roots:
        for root in args.roots:
            print(
                root.name,
                json.dumps(measure(root, args.seed), allow_nan=False),
                flush=True,
            )
    else:
        for peer in [False, True]:
            for fraction in [0.25, 0.4, 0.6]:
                for linked in [False, True]:
                    print(
                        peer,
                        fraction,
                        linked,
                        synthetic(args.seed, fraction, linked, peer),
                        flush=True,
                    )
