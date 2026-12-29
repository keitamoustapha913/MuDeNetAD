"""Estimate how much each candidate repair restores a healthy inventory."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .site_distant_swap import swaps
from .site_swap_inventory import Inventory
from .site_swap_inventory_check import load, report

WIDTHS = (1, 3, 5, 7, 11)


def gains(model, grids, *, per_cell=False):
    delta = grids - model.center
    total = delta.sum((1, 2))
    outputs = []
    for k in WIDTHS:
        correction = np.stack(
            [
                cv.boxFilter(
                    row, -1, (k, k), normalize=False, borderType=cv.BORDER_CONSTANT
                )
                for row in delta
            ]
        )
        # Difference between squared distances before and after the repair.
        gain = (
            correction * ((2 * total[:, None, None] - correction) @ model.inverse)
        ).sum(-1)
        outputs.append(gain.reshape(len(grids), -1))
    result = np.stack(outputs)
    if per_cell:
        result /= np.square(np.asarray(WIDTHS, dtype="f"))[:, None, None]
    return result


def examples(model, source, seed, *, per_cell=False):
    moved, mask, donor = swaps(source, seed)
    if seed % 2:
        _, other, _ = swaps(source, seed + 100)
        moved[mask] = source[donor][other]
    x = gains(model, moved, per_cell=per_cell).transpose(1, 2, 0)
    mask = mask.reshape(len(source), -1)
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(np.flatnonzero(~row), row.sum()) for row in mask])
    neg = x[np.arange(len(x))[:, None], ids]
    return torch.from_numpy(x[mask] - neg.reshape(-1, len(WIDTHS)))


@torch.random.fork_rng(devices=[])
def weights(groups, seed, steps=400):
    torch.manual_seed(seed)
    logits = torch.zeros(len(WIDTHS), requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.03)
    for i in range(steps):
        group = groups[i % len(groups)]
        batch = group[torch.randint(len(group), (256,))]
        loss = torch.nn.functional.softplus(-batch @ logits.softmax(0)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return logits.detach().softmax(0).numpy()


def folds(products, *, per_cell=False):
    groups = {}
    for key, (bank, source, _, _) in products.items():
        model = Inventory.learn(bank)
        data = torch.cat(
            [examples(model, source, seed, per_cell=per_cell) for seed in range(8)]
        )
        groups[key] = model, data
    for key, (model, _) in groups.items():
        others = [data for name, (_, data) in groups.items() if name != key]
        mix = np.stack([weights(others, seed) for seed in (42, 7)])
        print(key, mix.round(3), flush=True)

        def predict(x, model=model, mix=mix):
            values = gains(model, x, per_cell=per_cell)
            return np.concatenate(
                [
                    values,
                    values.mean(0, keepdims=True),
                    np.einsum("sw,wnc->snc", mix, values),
                ]
            )

        yield key, (predict(products[key][2]), predict(products[key][3]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--per-cell",
        action="store_true",
        help="Divide gains by nominal window area before fitting and scoring",
    )
    args = parser.parse_args()
    roots = args.roots
    if len({root.resolve() for root in roots}) != 5:
        parser.error("Supply five distinct collections")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    products, truth = {}, {}
    for root in roots:
        products[root], truth[root] = load(root)
    report(dict(folds(products, per_cell=args.per_cell)), truth)
