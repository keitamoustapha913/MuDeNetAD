"""Inspect the sides of independently aligned inventory parts for surface damage."""

import lzma
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_dense_prefix as pre
from . import shared_thread_context as context
from . import shared_thread_damage as thread
from . import shared_thread_extent as extent
from .shared_dense_archive import write_masks
from .shared_dense_prefix_report import axes
from .shared_dense_silhouette_report import report
from .shared_dense_unexplained_report import refits
from .shared_repeat_pose import Pose


@dataclass
class Lengths:
    ends: np.ndarray


def parts(im, pair, lengths, ends, profile):
    out = []
    for p, length in zip(pair, lengths, strict=True):
        end = ends[int(length > np.mean(ends))]
        pose = pre.whole(im, p, end, profile)
        angle = pose[1]
        axis = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        crop = pre.sample(
            im,
            pre.grid(np.array([angle]), np.arange(-16, 168), np.arange(-16, 17)),
            pose[2:],
        )[0]
        out.append((Pose(p[0], pose[2:], axis, crop), end))
    return out


def fit(rows, nt, held, ends, seed):
    train = [item for pair in rows[:nt] for item in pair]
    valid = [item for pair in rows[nt:held] for item in pair]
    model = thread.Damage.fit(Lengths(ends), train, valid, seed)
    if model is None:
        return None
    ctx = context.Context.fit(model, train + valid)
    if ctx.verified is None:
        return None
    net = thread.train(train, seed, pixels=True, augment=extent.mixed, steps=450)
    return extent.Extent(ctx, net, extent.calibrate(ctx, net, valid, seed))


def compare(check, rows, prior):
    outputs = {
        k: list(prior)
        for k in ("score", "depth", "unverified", "joint", "default", "calibrated")
    }
    if check is None:
        return outputs
    for i, (pair, old) in enumerate(zip(rows, prior, strict=True)):
        if old.any():
            continue
        proposals = check.context.decide(pair, old)
        for key in context.MODES:
            outputs[key][i] = proposals[key]
        if proposals["joint"].any():
            refined = check.decide(pair, old)
            outputs["default"][i] = refined["default"]
            outputs["calibrated"][i] = refined["joint"]
    return outputs


def aligned(training, run):
    poses, lengths, ends, profile = axes(training, run)
    rows = [
        parts(im, pair, spans, ends, profile)
        for im, pair, spans in zip(run.full, poses, lengths, strict=True)
    ]
    return rows, ends


def evaluate(root, archives, save_to=None):
    training = sorted(root.glob("train/good/*.png"))
    for run in refits(root, archives):
        rows, ends = aligned(training, run)
        check = fit(rows, run.nt, run.held, ends, run.seed)
        if check is not None:
            score, depth = check.context.verified
            yield f"{root.name} {run.seed} score {score:.5f} depth {depth} level {check.level}"
        outputs = compare(check, rows[run.held :], run.prior)
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_flank_{run.seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, run.seed, outputs["calibrated"], stream)
        for name, masks in outputs.items():
            changed = [
                str(p.relative_to(root))
                for p, a, b in zip(run.test, run.prior, masks, strict=True)
                if not np.array_equal(a, b)
            ]
            yield f"{root.name} {run.seed} {name} changed {changed}"
        yield from report(root, run.seed, run.test, {"prior": run.prior, **outputs})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    save_to = None
    if args[:1] == ["--save-to"]:
        save_to = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, save_to):
        print(line, flush=True)
