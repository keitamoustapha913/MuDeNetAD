"""Probe inventory discovery on synthetic freely oriented components."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import pose_shortfall as ps
from .length_continuity import prepare_sample
from .pose_exchange import Direction, Exchange, variants


def render(seed, lengths):
    return scene(seed, lengths)[0]


def scene(seed, lengths, replacement=None, *, mark=None):
    if len(lengths) > 4:
        raise ValueError("At most four synthetic components")
    rng = np.random.default_rng(seed)
    im = np.full((420, 420, 3), 34, "B")
    truth = np.zeros(im.shape[:2], "B")
    for slot, length in zip(rng.permutation(4)[: len(lengths)], lengths, strict=True):
        angle = rng.uniform(-np.pi, np.pi)
        v = np.array([np.cos(angle), np.sin(angle)])
        center = np.array(
            [105 + 210 * (slot % 2), 105 + 210 * (slot // 2)]
        ) + rng.integers(-9, 10, 2)
        if replacement is not None and length == replacement[0]:
            # Hold the head fixed and mark the segment changed by a swap.
            target = replacement[1]
            middle = center + v * target / 2
            box = cv.boxPoints(
                (
                    tuple(map(float, middle)),
                    (abs(target - length), 16),
                    float(np.rad2deg(angle)),
                )
            )
            cv.fillConvexPoly(truth, np.rint(box).astype("i"), 1)
        for off, w, h, col in [(0, length, 16, 185), (-(length - 18) / 2, 18, 24, 235)]:
            corners = cv.boxPoints(
                (tuple(map(float, center + v * off)), (w, h), float(np.rad2deg(angle)))
            )
            cv.fillConvexPoly(im, np.rint(corners).astype("i"), (col,) * 3)
            if length == mark:
                cv.fillConvexPoly(truth, np.rint(corners).astype("i"), 1)
    return im, truth.astype(bool)


def surplus_probe(lengths, *, support=False, paired=True, adaptive=False, start=400):
    from .pose_exchange import Revision
    from .pose_support import Support
    from .pose_surplus import Surplus

    train = [render(i, lengths) for i in range(32)]
    valid = [render(100 + i, lengths) for i in range(10)]
    data = prepare_sample(train, paired=False)
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        raise ValueError("Could not learn synthetic inventory")
    revision = Revision.fit(data, trained, valid=valid)
    detector = Surplus.fit(revision, trained[2] + trained[3])
    if adaptive:
        detector.support = Support.select(revision, data, valid, trained[3])
        if detector.support is None:
            raise ValueError("No validation support")
    elif support:
        detector.support = Support.learn(
            revision, data, valid, trained[3], paired=paired
        )
        if detector.support is None:
            raise ValueError("No validation support")
    for extra in [None, *sorted(set(lengths))]:
        trials = []
        for i in range(20):
            parts = tuple(lengths) if extra is None else (*lengths, extra)
            image, truth = scene(start + i, parts, mark=extra)
            row = revision.observe(image)
            methods = {}
            for name, options in [
                ("raw", {"confirm": False}),
                ("constant", {"constant": True}),
                ("profile", {}),
            ]:
                proposals = detector.candidates(image, row, **options)
                methods[name] = proposals or dict.fromkeys(
                    ps.SEEDS, np.zeros_like(truth)
                )
            trials.append((methods, truth))
        yield {
            "inventory": revision.observe.inventory,
            "model": detector.support.mode
            if detector.support is not None
            else "contours",
            "extra": extra,
            "length_errors": detector.support.errors if adaptive else None,
            "scores": summarize(trials),
        }


def exchange_probe(lengths):
    data = prepare_sample([render(i, lengths) for i in range(32)], paired=False)
    trained = ps.learn_prepared(data, [render(100 + i, lengths) for i in range(10)])
    observe, _, train, valid = trained
    model = Exchange.fit(observe.inventory, data[2], data[-1], train + valid)
    direction = Direction.fit(data, observe.inventory)
    classes = sorted(set(lengths))
    for target, extra in [(None, None)] + [
        (t, e) for t in classes for e in classes if t != e
    ]:
        parts = list(lengths)
        if target is not None:
            parts[parts.index(target)] = extra
        trials = []
        for i in range(20):
            image, truth = scene(300 + i, parts, (extra, target))
            trials.append((variants(image, observe(image), model, direction), truth))
        yield {"expected": target, "replacement": extra, "scores": summarize(trials)}


def summarize(trials):
    report = {}
    for method in trials[0][0]:
        report[method] = {}
        for seed in ps.SEEDS:
            pairs = [(m[method][seed], t) for m, t in trials]
            dice = [
                200 * (m & t).sum() / (m.sum() + t.sum()) for m, t in pairs if t.any()
            ]
            report[method][seed] = {
                "alarms": sum(int(m.any()) for m, _ in pairs),
                "overlap": sum(int(d > 0) for d in dice),
                "mean_dice": float(np.mean(dice)) if dice else None,
            }
    return report


def measure_collection(root):
    images = [ps.read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    data = prepare_sample(images, paired=False)
    valid = [ps.read(p) for p in sorted(root.glob("validation/good/*.png"))]
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        return
    observe, _, training, held = trained
    model = Exchange.fit(observe.inventory, data[2], data[-1], training + held)
    direction = Direction.fit(data, observe.inventory)
    for group in ps.GROUPS:
        trials = []
        for path in sorted((root / "test" / group).glob("*.png")):
            image = ps.read(path)
            outputs = variants(image, observe(image), model, direction)
            shape = image.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if group == "good"
                else load_mask(root, group, path, shape)
            )
            trials.append((outputs, truth))
        yield {"group": group, "count": len(trials), "scores": summarize(trials)}


def probe(lengths):
    train = [render(i, lengths) for i in range(32)]
    valid = [render(100 + i, lengths) for i in range(10)]
    data = prepare_sample(train, paired=False)
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        raise ValueError("Could not learn synthetic inventory")
    observe, reference, _, _ = trained
    report = {
        "inventory": observe.inventory,
        "limits": [reference[s][0] for s in ps.SEEDS],
    }
    for missing in [None, *sorted(set(lengths))]:
        parts = list(lengths)
        if missing is not None:
            parts.remove(missing)
        classes = sorted(set(lengths))
        expected = sorted(classes.index(n) for n in parts)
        exact = identities = alarms = 0
        for i in range(20):
            image = render(200 + i, parts)
            row = observe(image)
            exact += int(all(len(row[s]) == len(parts) for s in ps.SEEDS))
            identities += int(
                all(sorted(item[0] for item in row[s]) == expected for s in ps.SEEDS)
            )
            blank = np.zeros(image.shape[:2], bool)
            alarms += int(ps.infer(row, reference, image, blank, 42).any())
        report["complete" if missing is None else f"missing_{missing}"] = {
            "exact": exact,
            "correct_inventory": identities,
            "alarms": alarms,
        }
    return report


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--surplus", action="store_true")
    parser.add_argument("--support", action="store_true")
    parser.add_argument("--support-floor", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--start", type=int, default=400)
    args = parser.parse_args()
    if args.surplus or args.support or args.support_floor or args.adaptive:
        for lengths in [(102, 102), (100, 130, 159)]:
            for row in surplus_probe(
                lengths,
                support=args.support or args.support_floor,
                paired=not args.support_floor,
                adaptive=args.adaptive,
                start=args.start,
            ):
                print(json.dumps(row), flush=True)
        raise SystemExit
    if args.root:
        for row in measure_collection(args.root):
            print(json.dumps(row), flush=True)
        raise SystemExit
    for lengths in [(102, 102), (100, 100, 130, 159)]:
        print(json.dumps(probe(lengths)), flush=True)
    for row in exchange_probe((100, 100, 130, 159)):
        print(json.dumps(row), flush=True)
