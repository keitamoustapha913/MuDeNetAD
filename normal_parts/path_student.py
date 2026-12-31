"""Learn centerline evidence from normal views and partially hidden paths."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import straight_detail as surface
from .paired_links import GROUPS, orientation, read, support_bounds, thumbnail


def crop(image):
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    ends = support_bounds(small, thumbnail(image))
    if ends is None:
        return None
    left, right = ends[:, 0].round().astype(int)
    start = left + 6
    return start, small[:, start : right - 5]


def patches(images, tracks, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for im, track in zip(images, tracks, strict=True):
        if track is None:
            continue
        x, y, _ = track
        small = cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        target = (y.reshape(-1, 2).mean(1) - 0.5) / 2
        if len(target) < 48:
            continue
        for _ in range(6):
            i = rng.integers(len(target) - 47)
            u = x[0] // 2 + i
            v = round(target[i + 24]) + rng.integers(-32, -15)
            v = np.clip(v, 0, len(small) - 48)
            samples.append((small[v : v + 48, u : u + 48], target[i : i + 48] - v))
    return samples


@torch.random.fork_rng(devices=[])
def train(images, tracks, seed, *, hide=True, steps=300):
    samples = patches(images, tracks, seed)
    x, y = map(np.stack, zip(*samples, strict=True))
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 128 - 1
    y = torch.from_numpy(y).float()
    torch.manual_seed(seed)
    layers = []
    channels = 3
    for dilation in (1, 1, 2, 4, 2):
        layers.extend(
            [nn.Conv2d(channels, 8, 3, dilation=dilation, padding=dilation), nn.SiLU()]
        )
        channels = 8
    net = nn.Sequential(*layers, nn.Conv2d(8, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    grid = torch.arange(48)
    for step in range(steps):
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0008
        ids = torch.randint(len(x), (16,))
        inputs = x[ids]
        centers = torch.randint(48, (16, 1))
        gaps = (grid - centers).abs() < torch.randint(0, 8, (16, 1))
        if hide:
            inputs = torch.where(gaps[:, None, None, :], inputs.roll(15, 2), inputs)
        logits = net(inputs)[:, 0]
        target = torch.softmax(
            -0.5 * ((grid[None, :, None] - y[ids, None]) / 1.3) ** 2, 1
        )
        loss = -(target * logits.log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def track(net, image, width, *, reflect=True, temperature=0.65, floor=None):
    result = crop(image)
    if result is None:
        return None
    start, patch = result
    return decode(net, start, patch, width, reflect, temperature, floor)


@torch.no_grad()
def response(net, patch, reflect):
    x = torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).float() / 128 - 1
    pad = 12 if reflect else 0
    inputs = (
        nn.functional.pad(x[None], (pad, pad, 0, 0), "reflect") if reflect else x[None]
    )
    return net(inputs)[0, 0, :, pad : pad + patch.shape[1]]


def evidence(net, patch, reflect, temperature):
    logits = response(net, patch, reflect)
    prob = (logits / temperature).softmax(0)
    y = (prob * torch.arange(len(patch))[:, None]).sum(0).numpy()
    return y, prob.amax(0).numpy()


def bridge(y, confidence, floor):
    valid = np.flatnonzero(confidence >= floor)
    if len(valid) < 2:
        return None
    return np.interp(np.arange(len(y)), valid, y[valid]).astype("f")


def decode(net, start, patch, width, reflect, temperature, floor=None):
    y, confidence = evidence(net, patch, reflect, temperature)
    if floor is not None:
        y = bridge(y, confidence, floor)
        if y is None:
            return None
    cols = np.arange(2 * len(y))
    return (
        cols + 2 * start,
        np.interp(cols, np.arange(len(y)) * 2 + 0.5, 2 * y + 0.5),
        width,
    )


MODES = ((False, 1.0), (True, 1.0), (True, 0.65))


def localize(image, previous, student, detector, width, floor, turns):
    """Use a calibrated surface model on a learned path in an unseen image."""
    if previous.any():
        return previous
    oriented = np.rot90(image, turns)
    path = track(student, oriented, width, floor=floor)
    prediction = surface.localize(
        detector, oriented, path, max(1, round(width * 0.4)), np.rot90(previous, turns)
    )
    return np.rot90(prediction, -turns)


def variants(net, image, width, floor=None):
    result = crop(image)
    if result is None:
        return [None] * (len(MODES) + int(floor is not None))
    paths = [decode(net, *result, width, *mode) for mode in MODES]
    if floor is not None:
        paths.append(decode(net, *result, width, *MODES[-1], floor))
    return paths


def evaluate(root, turns, images, tracks, students, surfaces):
    import copy

    from localization_metrics import load_mask

    from .logical_scan_check import count

    width = float(np.median([p[2] for p in tracks["train"]]))
    radius = max(1, round(width * 0.4))
    records = {}
    for seed, student in students.items():
        models = [copy.deepcopy(surfaces[seed]) for _ in MODES]
        for model in models:
            model.limits = np.ones(4)
        error = [[] for _ in MODES]
        for group in ("train", "validation"):
            for image, teacher in zip(images[group], tracks[group], strict=True):
                for i, path in enumerate(variants(student, image, width)):
                    if path is None:
                        raise ValueError("Missing normal supports")
                    models[i].calibrate([surface.sample(image, path, radius)])
                    if group == "validation":
                        error[i].append(abs(path[1] - teacher[1]))
        metrics = [
            [float(np.concatenate(e).mean()), float(np.mean([d[[0, -1]] for d in e]))]
            for e in error
        ]
        floor = float(
            min(
                evidence(student, crop(im)[1], *MODES[-1])[1].min()
                for g in ("train", "validation")
                for im in images[g]
            )
        )
        models.append(models[-1])
        metrics.append(metrics[-1])
        rec = {
            "floor": floor,
            "limits": [m.limits.tolist() for m in models],
            "errors": metrics,
            "images": {},
        }
        for group in GROUPS:
            files = sorted((root / "test" / group).glob("*.png"))
            for file, image in zip(files, images[group], strict=True):
                outputs = []
                for path, model in zip(
                    variants(student, image, width, floor), models, strict=True
                ):
                    proposal = (
                        None
                        if path is None
                        else surface.proposals(
                            model,
                            surface.sample(image, path, radius),
                            path,
                            image.shape[:2],
                        )
                    )
                    outputs.append(proposal)
                if not any(outputs):
                    continue
                shape = image.shape[:2][::-1] if turns else image.shape[:2]
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else load_mask(root, group, file, shape)
                )
                options = [
                    None
                    if row is None
                    else [row[0], count(np.rot90(row[1][1], -turns), truth)[1:]]
                    for row in outputs
                ]
                rec["images"][group + "/" + file.stem] = [int(truth.sum()), options]
        records[str(seed)] = rec
    return {"width": width, "turns": turns, "runs": records}


def interruption_error(student, images, tracks, width):
    """Measure disagreement inside a hidden section of healthy validation paths."""
    errors = []
    rng = np.random.default_rng(0)
    for image, teacher in zip(images, tracks, strict=True):
        start, patch = crop(image)
        center = rng.integers(patch.shape[1] // 4, 3 * patch.shape[1] // 4)
        section = slice(center - 5, center + 5)
        hidden = patch.copy()
        hidden[:, section] = np.roll(hidden[:, section], 15, axis=0)
        _, path, _ = decode(student, start, hidden, width, True, 0.65)
        cols = slice(2 * section.start, 2 * section.stop)
        errors.append(float(np.abs(path[cols] - teacher[1][cols]).mean()))
    return errors


def collect(root, *, interruptions=False):
    train_images = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    found = orientation(np.stack([thumbnail(im) for im in train_images]))
    if found is None:
        return None
    turns, _ = found
    images = {"train": [np.rot90(im, turns) for im in train_images]}
    for g in ("validation",) if interruptions else ("validation", *GROUPS):
        folder = root / "validation/good" if g == "validation" else root / "test" / g
        images[g] = [np.rot90(read(p), turns) for p in sorted(folder.glob("*.png"))]
    tracks = {
        g: [surface.trace(im) for im in images[g]] for g in ("train", "validation")
    }
    if any(p is None for group in tracks.values() for p in group):
        return None
    radius = max(1, round(0.4 * np.median([p[2] for p in tracks["train"]])))
    samples = {
        g: [
            surface.sample(im, p, radius)
            for im, p in zip(images[g], tracks[g], strict=True)
        ]
        for g in tracks
    }
    students = {s: train(images["train"], tracks["train"], s) for s in (42, 7)}
    if interruptions:
        width = float(np.median([p[2] for p in tracks["train"]]))
        return {
            s: [
                interruption_error(
                    model, images["validation"], tracks["validation"], width
                )
                for model in (
                    train(images["train"], tracks["train"], s, hide=False),
                    student,
                )
            ]
            for s, student in students.items()
        }
    surfaces = {
        s: surface.fit(samples["train"], samples["validation"], s) for s in students
    }
    return evaluate(root, turns, images, tracks, students, surfaces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--interruptions", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r, interruptions=args.interruptions) for r in args.roots},
            allow_nan=False,
        )
    )
