"""Check whether reviewing local context distinguishes occlusions from damage."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contact_path_report import evaluate
from .shared_part_loss import (
    Check,
    Previous,
    crops,
    examples,
    outline,
    proposal,
    response,
    synth,
)


def challenge(check, valid, seed):
    bank = [c for im in valid for _, _, c in crops(im, check.moving)]
    samples = list(examples(check.model, bank, 123))
    if not samples:
        return
    rows, fields, targets = zip(*samples, strict=True)
    for name, values in check.scores(rows).items():
        dice = []
        for value, z, m in zip(values, fields, targets, strict=True):
            p = outline(z, len(m)) if value > check.limits[name] else np.zeros_like(m)
            dice.append(200 * (m & p).sum() / (m.sum() + p.sum()))
        print(
            seed,
            "erased",
            name,
            len(dice),
            np.count_nonzero(dice),
            f"{np.mean(dice):.3f}",
            file=sys.stderr,
            flush=True,
        )


def held(check, paths, seed):
    """Test clean and edited crops from unused normal training photos."""
    bank = [c for path in paths for _, _, c in crops(read(path), check.moving)]
    if not bank:
        return
    rng = np.random.default_rng(591)
    pairs = [synth(c, check.model[1].numpy(), rng) for c in bank]
    images = bank + [c for c, _ in pairs]
    fields = np.concatenate(
        [response(check.model, images[i : i + 16]) for i in range(0, len(images), 16)]
    )
    rows = [proposal(c, z) for c, z in zip(images, fields, strict=True)]
    n = len(bank)
    for name, values in check.scores(rows).items():
        alarms = values > check.limits[name]
        false = sum(
            flag and outline(z, len(c)).any()
            for flag, z, c in zip(alarms[:n], fields[:n], bank, strict=True)
        )
        dice = []
        for flag, z, (_, m) in zip(alarms[n:], fields[n:], pairs, strict=True):
            if m.any():
                p = outline(z, len(m)) if flag else np.zeros_like(m)
                dice.append(200 * (p & m).sum() / (m.sum() + p.sum()))
        if dice:
            print(
                seed,
                "held",
                name,
                n,
                false,
                len(dice),
                np.count_nonzero(dice),
                f"{np.mean(dice):.3f}",
                file=sys.stderr,
                flush=True,
            )


def run(roots, seed, cache=None, *, audit=None):
    it = iter(roots)

    def fit(images, valid, seed):
        root = next(it)
        check = Check.learn(images, valid, seed)
        if check is not None:
            challenge(check, valid, seed)
            held(check, sorted(root.glob("train/good/*.png"))[96:], seed)
        return check

    evaluate(roots, seed, cache, "shared_overlay_detail", Previous, fit, audit=audit)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
