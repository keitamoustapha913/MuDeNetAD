"""Learn both possible repair intervals when two observed lengths coincide."""

import numpy as np
import torch
from torch import nn

from . import extent_dense, site_span_edit, site_twin
from .axis_balance import outline
from .site_joint_completion import reliable

METHODS = ("joint_completion", "exchange_narrow", "exchange_fixed", "exchange_extent")


def simulate(pairs, position, count):
    # Draw independently to keep natural variation between repeated lengths.
    source = pairs[torch.randint(len(pairs), (count,))]
    donor = pairs[torch.randint(len(pairs), (count,))]
    changed = source.clone()
    row = torch.arange(count)
    col = torch.randint(2, (count,))
    copy = row % 3 == 0
    changed[row[copy], col[copy]] = donor[row[copy], 1 - col[copy]]
    shortened = row % 3 == 1
    changed[row[shortened], col[shortened]] = (
        torch.rand(int(shortened.sum())) * pairs.min()
    )
    interval = (position >= source[:, :1]) & (position < source[:, 1:])
    target = interval & copy[:, None]
    return changed, target.float()


def fit(lengths, width, seed):
    pairs = torch.tensor(np.sort(lengths, axis=1), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = site_span_edit.StripNet(width, True)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(600):
            x, target = simulate(pairs, net.position, 128)
            pred = net(x)
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, target[:, None].expand_as(pred)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def probe(net, lengths):
    """Count alarms before gating on intact pairs and two same-rank swaps."""
    pairs = np.sort(lengths, axis=1)
    batches = [pairs]
    for column in pairs.T:
        batches.append(np.column_stack([column, np.roll(column, 1)]))
    return tuple(
        int((site_span_edit.scores(net, batch).mean(1) > 0.5).any(1).sum())
        for batch in batches
    )


def review(record, twin, net, shape):
    scores, ends, grid = record
    expected, _, third = twin.span.limits
    if len(scores) < 3 or scores[2] > third or scores[1] < twin.span.weak:
        return {}
    prob = site_span_edit.scores(net, ends[None, :2])[0]
    common = prob.mean(0) > 0.5
    if not common.any():
        return {}
    lo, hi = np.flatnonzero(common)[[0, -1]]

    def project(a, b):
        return outline(shape, grid, twin.bounds, [(0, a, b), (1, a, b)])

    narrow = site_span_edit.outline(
        shape,
        grid,
        np.stack([common, common]),
        twin.span.dense[-1][-1],
        int(expected.mean()),
    )
    return {
        "exchange_narrow": narrow,
        "exchange_fixed": project(*expected),
        "exchange_extent": project(lo, hi + 1),
    }


def extend(root, previous, inventory, origins, *, prepared=None):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(v[METHODS[0]]) for key in METHODS} for s, v in previous.items()
    }
    for seed, (_, span) in inventory.items():
        if span is None:
            continue
        twin = site_twin.Twin.learn(span, load_normals(root / "train/good"), seed)
        if twin is None:
            continue
        val = load_normals(root / "validation/good")
        lengths = reliable(
            [extent_dense.observe(im, span.dense)[1][:2] for im in val], span.limits
        )
        if len(lengths) < 2:
            continue
        net = fit(lengths, twin.templates.shape[-1], seed)
        if prepared is not None:
            prepared[seed] = inventory[seed][0], twin, net
        paths = sorted(root.glob("test/*/*.png"))
        for i, (path, row, initial, edit) in enumerate(
            zip(paths, result[seed][METHODS[0]], *origins[seed], strict=True)
        ):
            if initial[2] or not row[2] or row[2] != edit[2]:
                continue
            image = read(path)
            shape = image.shape[:2]
            choices = review(extent_dense.observe(image, span.dense), twin, net, shape)
            if not choices:
                continue
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in choices.items():
                result[seed][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
