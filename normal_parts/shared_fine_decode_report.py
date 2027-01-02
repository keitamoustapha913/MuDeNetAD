"""Compare output resolution and context on the same images and photo alarms."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_fine_decode import Detail, fit, modify, predict, reduce_image
from .shared_patch_heads_report import maps, predictions
from .shared_tally_gate import gate, limit, scale_maps
from .shared_texture_consistency_report import add, summary
from .shared_witness import sample


def inputs(root):
    train, valid, test = [
        sorted(root.glob(p + "/*.png"))
        for p in ("train/good", "validation/good", "test/*")
    ]
    rng = np.random.default_rng(42)
    coarse = []
    refs = []
    fake = []
    edits = []
    masks = []
    for i, path in enumerate(train):
        im = read(path)
        coarse.append(sample(im))
        if i < 64:
            refs.append(reduce_image(im))
        elif i < 192:
            altered, mask = modify(im, rng, i % 2 == 0)
            fake.append(sample(altered))
            edits.append(reduce_image(altered))
            masks.append(mask)
    images = []
    shapes = []
    for path in valid + test:
        im = read(path)
        coarse.append(sample(im))
        images.append(reduce_image(im))
        shapes.append(im.shape[:2])
    parts = torch.stack(coarse).split([len(train), len(valid), len(test)])
    return (
        parts,
        (torch.stack(fake), np.stack(masks)),
        refs,
        edits,
        images,
        test,
        shapes[len(valid) :],
    )


def contexts(parts, extra):
    for seed, tests, _, net, held, _ in predictions(*parts, extra=extra):
        yield seed, tests["stronger"], maps(net, held).amax(1)


def strength(logits):
    return logits.flatten(1).topk(16, dim=1).values.mean(1)


def decisions(logits, threshold, prior):
    alert = strength(logits) > threshold
    fine = logits > 0
    coarse = torch.nn.functional.avg_pool2d(logits, 8, 8) > 0
    old = prior.any()
    return {
        "peak_fixed": prior,
        "detail": fine[0] & alert[0],
        "joint": fine[1] & alert[1],
        "joint_small": coarse[1] & alert[1],
        "detail_prior": fine[0] & old,
        "joint_prior": fine[1] & old,
        "small_prior": coarse[1] & old,
    }


def evaluate(root, data, source=contexts):
    parts, extra, refs, edits, images, test, shapes = data
    n = len(parts[1])
    detail = Detail(refs)
    archive = Path("shared_patch_contour_results.txt").read_text().splitlines()
    for seed, raw, modified in source(parts, extra):
        context = scale_maps(raw, 32)[32:]
        synthetic = scale_maps(torch.cat([raw[:32], modified]), 32)[32:]
        prior = gate(context, context.flatten(1).amax(1), n)[2]
        models = fit(detail, edits, extra[1], synthetic, seed)
        healthy = torch.stack(
            [
                strength(predict(detail, models, im, c))
                for im, c in zip(images[:n], context[:n])
            ]
        )
        threshold = torch.stack([limit(x) for x in healthy.T])
        rows = {}
        for i, path in enumerate(test):
            logits = predict(detail, models, images[n + i], context[n + i])
            masks = decisions(logits, threshold, prior[i])
            shape = shapes[i]
            label = path.parent.name
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            add(
                rows,
                label,
                truth,
                {
                    key: cv.resize(
                        mask.numpy().astype("uint8"),
                        shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    ).astype(bool)
                    for key, mask in masks.items()
                },
            )
        lines = list(summary(f"{root.name} net{seed}", rows))
        if lines[0] not in archive:
            raise ValueError(f"Archived baseline changed: {lines[0]}")
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, inputs(root))
