"""Measure attachment orientation on recombined normal pairs with known axes."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals
from .landmark_inventory import LandmarkInventory
from .paired_direction import PairedDirection, candidates, examples, fit, sample
from .paired_extent import PairedExtent, aligned, lengths
from .paired_profiles import PairedProfiles


def assemble(image, grid, stops, radius, rotation):
    """Place two aligned normal crops back to back with known attachment points."""
    size = int(np.ceil(24 * radius))
    center = size // 2
    points = np.float32([[center - radius, center], [center + radius, center]])
    y, x = np.mgrid[:size, :size]
    canvas = np.full((size, size, 3), np.median(image), np.uint8)
    for i, sign in enumerate((-1, 1)):
        along = (x - points[i, 0]) * sign
        across = y - center
        support = (
            (along >= -radius)
            & (along < (stops[i] - 5) * radius / 10)
            & (abs(across) < 1.25 * radius)
        )
        u = grid[i, 24, 6] - grid[i, 24, 5]
        u = u / np.linalg.norm(u)
        v = u[::-1] * [1, -1]
        xy = grid[i, 24, 5] + along[support, None] * u + across[support, None] * v
        # Remap only the narrow crop.
        canvas[support] = cv.remap(
            image, xy.astype("f")[:, None], None, cv.INTER_LINEAR
        )[:, 0]
    matrix = cv.getRotationMatrix2D((center, center), rotation, 1)
    canvas = cv.warpAffine(canvas, matrix, (size, size), borderMode=cv.BORDER_REFLECT)
    return (
        canvas,
        points @ matrix[:, :2].T + matrix[:, 2],
        np.array([180, 0]) - rotation,
    )


def probe(pair, detector, validation):
    inventory, extent = pair.inventory, pair.extent
    radius = inventory.radius
    rows = {name: [] for name in ("intact", "shortened")}
    for j, image in enumerate(validation):
        points, _ = inventory.model.locate(image)
        views, grid = aligned(image, points[:2], radius)
        observed = lengths(extent.net, views[None])[0]
        if not extent.accepts(observed):
            continue
        grid = grid[observed.argsort()]
        for name, results in rows.items():
            stops = extent.expected.copy()
            if name == "shortened":
                stops[0] -= round(np.ptp(stops) * 0.6)
            scene, anchors, truth = assemble(image, grid, stops, radius, j * 137 % 360)
            old, before = aligned(scene, anchors, radius)
            vector = before[:, 24, 35] - before[:, 24, 5]
            initial = np.rad2deg(np.arctan2(vector[:, 1], vector[:, 0]))
            theta, confidence = detector.estimate(scene, anchors, radius)
            new, _ = sample(scene, anchors, radius, theta[:, None], compact=False)
            angles = np.stack([initial, theta])
            error = abs((angles - truth + 180) % 360 - 180)
            endpoints = lengths(extent.net, np.stack([old, new[:, 0]]))
            results.append((error, endpoints, confidence))
    out = {}
    for name, results in rows.items():
        if not results:
            raise ValueError("No compatible validation pairs")
        errors, endpoints, confidence = map(np.stack, zip(*results))
        record = {
            "pairs": len(results),
            "above_floor": int((confidence >= detector.floor).sum()),
        }
        for index, method in enumerate(("original", "learned")):
            error = errors[:, index]
            repairs = [extent.intervals(o) for o in endpoints[:, index]]
            record[method] = {
                "both_within_10_degrees": int((error.max(1) <= 10).sum()),
                "reversals": int((error > 90).sum()),
                "median_error_degrees": float(np.median(error)),
                "any_repair": sum(bool(r) for r in repairs),
                "correct_shortening_proposal": int(
                    sum(
                        len(r) == 1 and r[0][0] == 0 and r[0][2] == extent.expected[0]
                        for r in repairs
                    )
                )
                if name == "shortened"
                else None,
            }
        out[name] = record
    return out


def train_control(pair, train, validation, seed, initialization, augment):
    """Refit only the direction scorer while holding landmark and length models fixed."""
    if not augment:
        return PairedDirection.learn(pair, train, validation, initialization)
    inventory, extent = pair.inventory, pair.extent
    radius = inventory.radius
    samples, angles = examples(train, inventory, extent)
    rng = np.random.default_rng(seed)
    for image in train:
        points, scores = inventory.model.locate(image)
        if scores[1] < inventory.threshold:
            continue
        views, grid = aligned(image, points[:2], radius)
        observed = lengths(extent.net, views[None])[0]
        if np.max(abs(np.sort(observed) - extent.expected)) > extent.tolerance:
            continue
        stops = extent.expected.copy()
        stops[0] -= rng.integers(0, np.ptp(stops))
        scene, anchors, truth = assemble(
            image, grid[observed.argsort()], stops, radius, rng.uniform(0, 360)
        )
        samples.append(candidates(scene, anchors, radius))
        angles.append(truth % 360)
    with torch.random.fork_rng(devices=[]):
        net = fit(samples, angles, initialization)
    detector = PairedDirection(net, 0.0, len(samples))
    detector.floor = min(
        detector.estimate(im, inventory.model.locate(im)[0][:2], radius)[1]
        for im in validation
    )
    return detector


def run(root, seed, initialization=None, augment=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    landmarks = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(landmarks, validation, fixed=False)
    pair = PairedProfiles.learn(inventory, train, validation, seed)
    if pair is None:
        raise ValueError("No complementary pair")
    pair.extent = PairedExtent.learn(inventory, pair.box, train, validation, seed)
    if pair.extent is None:
        raise ValueError("No compatible length model")
    detector = train_control(
        pair,
        train,
        validation,
        seed,
        seed if initialization is None else initialization,
        augment,
    )
    if detector is None:
        raise ValueError("No direction model")
    return probe(pair, detector, validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initialization", type=int)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(
        json.dumps(
            run(args.root, args.seed, args.initialization, args.augment), indent=2
        )
    )
