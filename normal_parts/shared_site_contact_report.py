"""Evaluate neural separation of touching components on the same baseline masks."""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_mobile_sites import chroma, discover
from .shared_site_completion import size
from .shared_site_contact import areas, classifier, remainder, segment, templates, train
from .shared_site_direction_report import evaluate as previous
from .shared_site_shuffle import examples
from .shared_site_solidity_report import summarize
from .shared_texture_consistency_report import add


def evaluate(root, cache=None, collect=None):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    if not images or not valid:
        raise ValueError("Missing healthy photos")
    cut, n, a, b, active = discover(
        [chroma(im) for im in images], [chroma(im) for im in valid]
    )
    eligible = active and a == len(images) and b == len(valid)
    print(root.name, n, a, b, int(eligible), flush=True)
    if not eligible:
        return
    if cache is None:
        cache = {}

        def save(seed, p, mask):
            cache[f"{seed}/{p.relative_to(root)}"] = np.packbits(mask)

        with redirect_stdout(io.StringIO()):
            previous(root, collect=save)

    side = size([chroma(im) for im in images], cut)
    bank = examples(images, cut, side)
    sizes = areas(images + valid, cut)
    print(root.name, "areas", sizes.min(), sizes.max(), flush=True)
    bank_templates = templates(bank)
    rows = {42: {}, 7: {}}
    for seed, values in rows.items():
        nets = {
            "template": lambda crop: remainder(crop, bank_templates),
            "plain": classifier(train(bank, seed, normalized=False)),
            "norm": classifier(train(bank, seed)),
        }
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            shape = im.shape[:2]
            label = path.parent.name
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            prior = (
                np.unpackbits(
                    cache[f"{seed}/{path.relative_to(root)}"], count=truth.size
                )
                .reshape(shape)
                .astype(bool)
            )
            outputs = {"prior": prior}
            for name, net in nets.items():
                count, mask = segment(im, cut, side // 2, sizes.max(), net)
                outputs[name] = mask if mask.any() else prior
                outputs[name + "_count"] = mask if count == n and mask.any() else prior
                outputs[name + "_size"] = (
                    mask if count == n and mask.sum() >= sizes.min() * 2 else prior
                )
                _, pair = segment(im, cut, side // 2, 2 * int(sizes.min()) - 1, net)
                outputs[name + "_pair"] = pair if count == n and pair.any() else prior
                if name == "norm":
                    accept = count == n and pair.sum() >= 2 * int(sizes.min())
                    outputs["both"] = pair if accept else prior
                    outputs["refine"] = outputs["template_pair"] if accept else prior
            if collect is not None:
                collect(seed, path, outputs["refine"])
            if not np.array_equal(prior, outputs["refine"]):
                print(
                    root.name,
                    seed,
                    "changed",
                    path.parent.name,
                    path.stem,
                    prior.sum(),
                    outputs["refine"].sum(),
                    (outputs["refine"] & truth).sum(),
                    flush=True,
                )
            add(values, label, truth, outputs)
        summarize(root, {seed: values})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
