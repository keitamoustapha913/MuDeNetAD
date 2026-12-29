"""Audit broad mobile inventory alarms added to empty regional repair masks."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_pattern_mass as mass
from .site_distant_swap_dice import summarize
from .site_swap_inventory_check import load
from .site_swap_repair import folds


def records(base, proposals, area, hit):
    movement, extra = proposals
    masks = [base]
    for more in extra:
        masks.extend(mass.combine(base, more, movement))
    # Do the learned outlines beat simply flagging the whole photo on new alarms?
    added = masks[-1] & ~base
    masks.append(base | added.any(1)[:, None])
    return np.stack(
        [np.stack([(m * area).sum(1), hit.sum(1), (m * hit).sum(1)], 1) for m in masks],
        1,
    )


def details(base, proposals, area, hit):
    movement, extra = proposals
    _, gated = mass.combine(base, extra[-1], movement)
    added = gated & ~base
    p = (added * area).sum(1)
    h = (added * hit).sum(1)
    a = hit.sum(1)
    return {
        "new overlap": int((h > 0).sum()),
        "new Dice above 50%": int((4 * h > p + a).sum()),
        "coverage": round(float(added[added.any(1)].mean()), 4) if added.any() else 0,
        "precision": round(float(h.sum() / max(1, p.sum())), 4),
    }


def report(repairs, proposals, truth):
    for i, seed in enumerate((42, 7)):
        rows = []
        for name, (v, t) in repairs.items():
            base = t[-2 + i] > v[-2 + i].max()
            trial = proposals[name][i]
            row = records(base, trial, *truth[name])
            print(
                seed,
                name,
                trial[0].round(3).tolist(),
                *[a.round(3).tolist() for a in summarize(row)],
                flush=True,
            )
            print(seed, name, details(base, trial, *truth[name]), flush=True)
            rows.append(row)
        print(
            seed,
            "all",
            *[a.round(3).tolist() for a in summarize(np.concatenate(rows))],
            flush=True,
        )


def check(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    products, truth, proposals = {}, {}, {}
    for root in roots:
        products[root], truth[root] = load(root)
        group = mass.photos(root)
        proposals[root] = [mass.proposals(group, s) for s in (42, 7)]
        print(root.name, "prepared", flush=True)
    report(dict(folds(products, per_cell=True)), proposals, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(parser.parse_args().roots)
