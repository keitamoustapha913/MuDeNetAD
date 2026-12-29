"""Use learned mobile edits where healthy discovery qualifies and pattern scores elsewhere."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_pattern_mass as mass
from .site_distant_swap_dice import summarize
from .site_set_edit_check import check as compact
from .site_swap_inventory_check import load
from .site_swap_repair import folds

METHODS = (
    "count",
    "matched",
    "shuffled",
    "learned_count",
    "all",
    "points",
    "shape",
    "photo",
    "rotated",
)


SPAN_METHODS = (
    "shape",
    "rule",
    ("local", 0.25),
    ("context", 0.25),
    ("context", 0.35),
    ("context", 0.5),
)


def route(base, proposals, mobile, area, hit, *, methods=METHODS):
    if mobile is None:
        movement, extra = proposals
        _, mask = mass.combine(base, extra[-1], movement)
        values = np.stack([(mask * area).sum(1), hit.sum(1), (mask * hit).sum(1)], 1)
        return np.repeat(values[:, None], len(methods), axis=1)
    groups = []
    for key in methods:
        rows = np.asarray(mobile[key])
        counts = rows[(rows[:, 0] + rows[:, 1]) > 0, 2:]
        if not np.array_equal(counts[:, 1], hit.sum(1)):
            raise ValueError("Inconsistent test order or reference pixel counts")
        groups.append(counts)
    return np.stack(groups, 1)


def report(repairs, proposals, truth, mobile, *, methods=METHODS):
    print(methods)
    for i, seed in enumerate((42, 7)):
        rows = []
        for name, (v, t) in repairs.items():
            base = t[-2 + i] > v[-2 + i].max()
            rows.append(
                route(
                    base,
                    proposals[name][i],
                    mobile[name].get(seed),
                    *truth[name],
                    methods=methods,
                )
            )
        print(
            seed,
            *[x.round(3).tolist() for x in summarize(np.concatenate(rows))],
            flush=True,
        )


LINK_METHODS = ("base", "color", "both", "bounded")


def link_routes(mobile, links):
    # A reliable mobile inventory keeps priority over paired discovery.
    result = links.copy()
    for seed, rows in mobile.items():
        chosen = rows.get(("context", 0.25), rows["shape"])
        result[seed] = dict.fromkeys(LINK_METHODS, chosen)
    return result


def check(roots, *, spans=False, links=False, transfer=False, cells=False):
    transfer = transfer or cells
    links = links or transfer
    sources = {} if transfer else None
    spans = spans or links
    methods = LINK_METHODS if links else SPAN_METHODS if spans else METHODS
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    products, truth, proposals, mobile = {}, {}, {}, {}
    for root in roots:
        mobile[root] = compact(root, spans=spans, sources=sources)
        if spans:
            for rows in mobile[root].values():
                if "rule" not in rows:
                    rows.update(dict.fromkeys(SPAN_METHODS, rows["shape"]))
        if links:
            from .site_link_edit_check import check as paired

            alternatives = paired(root) if len(mobile[root]) < 2 else {}
            mobile[root] = link_routes(mobile[root], alternatives)
        products[root], truth[root] = load(root)
        proposals[root] = [None, None]
        if len(mobile[root]) < 2:
            group = mass.photos(root)
            for i, seed in enumerate((42, 7)):
                if seed not in mobile[root]:
                    proposals[root][i] = mass.proposals(group, seed)
    if transfer:
        from .site_edit_transfer_check import METHODS as transfer_methods
        from .site_edit_transfer_check import extend

        methods = transfer_methods
        mobile = {root: extend(root, rows, sources) for root, rows in mobile.items()}
    if cells:
        from . import site_stable_cells_check as stable

        methods = stable.METHODS
        mobile = {root: stable.extend(root, rows) for root, rows in mobile.items()}
    report(
        dict(folds(products, per_cell=True)),
        proposals,
        truth,
        mobile,
        methods=methods,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser.add_argument("--spans", action="store_true")
    parser.add_argument(
        "--links",
        action="store_true",
        help="Include length edits and try paired supports when mobile discovery declines",
    )
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Try transferring mobile edit reasoning to regional inventories after paired discovery",
    )
    parser.add_argument(
        "--cells",
        action="store_true",
        help="After transfer, learn stable spatial cells before falling back to pattern repair",
    )
    args = parser.parse_args()
    check(
        args.roots,
        spans=args.spans,
        links=args.links,
        transfer=args.transfer,
        cells=args.cells,
    )
