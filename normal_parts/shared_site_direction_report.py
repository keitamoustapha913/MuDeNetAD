"""Compare visible extension selection with learned direction from the body."""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_pigment_report import recount
from .shared_site_bends import features, patches, restore, scale, train
from .shared_site_completion import fit
from .shared_site_completion_report import dataset
from .shared_site_direction import bodies, compare, consensus, measure
from .shared_site_direction import fit as direction_fit
from .shared_site_shuffle_report import evaluate as previous
from .shared_texture_consistency_report import add


def evaluate(root, cache=None, collect=None):
    group = dataset(root)
    if group is None:
        return
    data, cal, tests, _ = group
    paths = sorted(root.glob("test/*/*.png"))
    if cache is None:
        cache = {}

        def save(seed, path, mask):
            cache[f"{seed}/{path.relative_to(root)}"] = np.packbits(mask)

        with redirect_stdout(io.StringIO()):
            previous(root, collect=save)
    region = fit(data, 42)[1]
    train_paths = sorted(root.glob("train/good/*.png"))[:96]
    count = len(data) // len(train_paths)
    bank = np.concatenate(
        [
            patches(read(p), data[i * count : (i + 1) * count], region)
            for i, p in enumerate(train_paths)
        ]
    )
    valid = np.concatenate(
        [
            patches(read(p), items, region)
            for items, p in zip(
                cal, sorted(root.glob("validation/good/*.png")), strict=True
            )
        ]
    )
    scans = [
        patches(read(p), items, region) if items else None
        for p, (_, _, items) in zip(paths, tests, strict=True)
    ]
    limits = scale(bank)
    print(root.name, "window", *bank.shape[2:4], *limits[0], *limits[1], flush=True)

    x = bodies(data)
    ends = features(bank, limits)
    val = bodies([item for group in cal for item in group])
    val_ends = features(valid, limits)
    views = [
        (bodies(items), features(scan, limits)) if items else None
        for (_, _, items), scan in zip(tests, scans, strict=True)
    ]
    for seed in (42, 7):
        model = direction_fit(x, ends, seed)
        detector = train(ends, seed)
        gray = train(features(bank, limits, True), seed)
        ref = measure(val, val_ends, model, detector, gray)
        combined = measure(
            torch.cat((x, val)), torch.cat((ends, val_ends)), model, detector, gray
        )
        second = (
            direction_fit(x, ends, seed + 1),
            train(ends, seed + 1),
            train(features(bank, limits, True), seed + 1),
        )
        second_ref = measure(torch.cat((x, val)), torch.cat((ends, val_ends)), *second)
        keys = (
            ["consensus"]
            + list(compare(ref, ref))
            + [
                "combined_" + key
                for key in ("body_network", "body_strict", "body_agree")
            ]
        )
        print(
            root.name,
            seed,
            "agree",
            int((ref["body_network"][1] == ref["visible_network"][1]).sum()),
            len(val),
            flush=True,
        )
        rows = {}
        for p, (label, truth, items), view in zip(paths, tests, views, strict=True):
            prior = (
                np.unpackbits(cache[f"{seed}/{p.relative_to(root)}"], count=truth.size)
                .reshape(truth.shape)
                .astype(bool)
            )
            outputs = {"prior": prior}
            if items:
                raw = measure(*view, model, detector, gray)
                values = compare(raw, ref)
                values.update(
                    {"combined_" + k: v for k, v in compare(raw, combined).items()}
                )
                second_scores = compare(measure(*view, *second), second_ref)
                values["consensus"] = consensus(
                    values["combined_body_strict"], second_scores["body_strict"]
                )
            for name in keys:
                extra = np.zeros_like(truth)
                if items:
                    scores, flip, masks = values[name]
                    i = scores.argmax()
                    if scores[i] > 0:
                        extra = restore(
                            masks[i], flip[i], region, items[i][-1], truth.shape
                        )
                outputs[name] = prior | extra
            if collect is not None:
                collect(seed, p, outputs["combined_body_strict"])
            add(rows, label, truth, outputs)
        for name, group in rows.items():
            damage = [
                (a, h, p) for label, a, h, p in group if label == "structural_anomalies"
            ]
            avg = np.mean([200 * h / (a + p) for a, h, p in damage])
            gains = [
                i
                for i, (before, after) in enumerate(
                    zip(
                        [v for v in rows["prior"] if v[0] == "structural_anomalies"],
                        damage,
                        strict=True,
                    )
                )
                if not before[2] and after[1]
            ]
            print(
                root.name,
                seed,
                name,
                recount(group),
                f"{avg:.3f}",
                int(sum(h for a, h, p in damage)),
                int(sum(p - h for a, h, p in damage)),
                gains,
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
