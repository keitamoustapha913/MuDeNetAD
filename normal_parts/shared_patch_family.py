"""Check residual matches against the healthy distribution of component sizes."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_patch_center as center
from . import shared_patch_queries as q
from . import shared_patch_remainder as rem


def descriptors(scan):
    modes, patterns, frames, _cut, rows = scan
    count = sum(n for _, n in modes)
    shape = patterns[0].shape
    crops = np.zeros((len(rows), count + 1, *shape), "f")
    labels = np.full((len(rows), count + 1), len(modes))
    for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
        for j, (_, label, m, _) in enumerate(row):
            crops[i, j] = cv.warpAffine(frame, m, shape[::-1])
            if j < count:
                labels[i, j] = label
    return torch.from_numpy(crops), torch.from_numpy(labels)


@torch.random.fork_rng(devices=[])
def classify(crops, labels, modes, nt, seed, joint):
    torch.manual_seed(seed)
    target = torch.tensor([n for _, n in modes] + [1])
    net = nn.Sequential(
        nn.Flatten(-2),
        nn.Linear(crops.shape[-1] * crops.shape[-2], 48),
        nn.SiLU(),
        nn.Linear(48, len(target)),
    )
    x = crops[:nt]
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(180):
        out = net(x + torch.randn_like(x) * 0.025)
        loss = nn.functional.cross_entropy(out.flatten(0, 1), labels[:nt].flatten())
        if joint:
            loss = loss + (out.softmax(-1).sum(1) - target).square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(crops).softmax(-1)


def alarms(prob, modes, held):
    counts = torch.tensor([n for _, n in modes])
    p = prob[:, :, :-1].sum(1)
    amount = p.sum(1)
    low = amount < amount[:held].min()
    high = amount > amount[:held].max()
    change = p - counts
    mismatch = change.amax(1) > change[:held].amax()
    return low, high, mismatch, change


def score(scan, prob, held, prior, truth, area, mass):
    modes, _patterns, _frames, _cut, rows = scan
    low, high, mismatch, change = alarms(prob, modes, held)
    groups = [[] for _ in range(6)]
    scarce = mass < mass[:held].min()
    abundant = mass > mass[:held].max()
    for i, ((base, _), (label, gt)) in enumerate(
        zip(prior, truth, strict=True), start=held
    ):
        masks = [base] * len(groups)
        if not base.any():
            region = np.zeros_like(area)
            category = int(change[i].argmax())
            for j, (_, _, m, mask) in enumerate(rows[i]):
                if int(prob[i, j].argmax()) == category:
                    region[mask] = 1
            shape = gt.shape[::-1]
            wide = cv.resize(area, shape, interpolation=cv.INTER_NEAREST) > 0
            local = cv.resize(region, shape, interpolation=cv.INTER_NEAREST) > 0
            masks[1] = wide if low[i] else local if high[i] or mismatch[i] else base
            masks[2] = wide if scarce[i] else base
            masks[3] = wide if scarce[i] else local if abundant[i] else base
            masks[4] = wide if scarce[i] else local if high[i] or mismatch[i] else base
            masks[5] = (
                wide if scarce[i] else local if abundant[i] or mismatch[i] else base
            )
        for group, mask in zip(groups, masks, strict=True):
            group.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))
    return [center.summarize(group) for group in groups]


def prepare(state, row, valid_pts, data, valid):
    k, n = row[:2]
    _, _, train, _, test = data
    nt = len(train)
    held = nt + len(valid)
    points = torch.cat([state[3], valid_pts, state[5]])[:, :n].numpy()
    images = torch.cat([train, valid, test])[:, 0].numpy()
    area = state[1]
    result = rem.scan(images, area, points, k, nt)
    mass = rem.material(images, area, points, k, nt, held)
    return result, mass, nt, held


def evaluate(state, row, valid_pts, data, valid, seed):
    result, mass, nt, held = prepare(state, row, valid_pts, data, valid)
    k, n = row[:2]
    truth = data[3]
    area = state[1]
    if result is None or mass is None:
        yield "no_family"
        return
    modes, _, _, _, rows = result
    expected = [i for i, (_, qty) in enumerate(modes) for _ in range(qty)]
    matches = np.array(
        [sorted(j for _, j, *_ in r[: len(expected)]) == expected for r in rows]
    )
    header = ",".join(f"{size}x{qty}" for size, qty in modes)
    yield f"family {header} {matches[:nt].sum()} {matches[nt:held].sum()}"
    prior = list(center.predictions(state, n, k, [g.shape for _, g in truth]))
    missed = [
        int(g.sum())
        for (mask, _), (label, g) in zip(prior, truth, strict=True)
        if label == "logical_anomalies" and not (mask & g).any()
    ]
    yield f"misses {len(missed)} {sum(v > 100000 for v in missed)}"
    crops, labels = descriptors(result)
    for joint in (False, True):
        prob = classify(crops, labels, modes, nt, seed, joint)
        names = ("prior", "classifier", "shortage", "amount", "combined", "amount_mix")
        for name, value in zip(
            names, score(result, prob, held, prior, truth, area, mass), strict=True
        ):
            yield f"{'joint' if joint else 'single'} {name} {value}"


def run(roots, seeds=(42, 7), evaluator=evaluate, on_inventory=None):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    rows = [q.prepare(root) for root in roots]
    tests = {}
    for seed in seeds:
        net = q.train([r[2][2] for r in rows], seed)
        for i, root in enumerate(roots):
            row = rows[i]
            _k, n, training, valid, _ = row
            weight = q.fit(q.embed(training[2], net), n)
            a, pts = q.rank(training, net, weight)
            b, _ = q.rank(valid, net, weight)
            prefix = f"{root.name} {seed}"
            if not center.occ.stable(a, b, n):
                yield prefix + " inactive"
                continue
            if i not in tests:
                tests[i] = (
                    center.load(root, row, annotated=on_inventory is None),
                    center.occ.gray(sorted(root.glob("validation/good/*.png"))),
                )
            data, gray = tests[i]
            state = center.inventory(row, (a, pts, net, weight), seed, data, "rerank")
            if isinstance(state, str):
                yield f"{prefix} {state}"
                continue
            samples = data[1]
            weight = q.fit(q.embed(samples[0][1], net), n)
            _, vp = q.rank((samples[1][2], valid[1], samples[1][1]), net, weight)
            if on_inventory is not None:
                on_inventory(root, state, row, vp, data, gray, seed)
                continue
            for line in evaluator(state, row, vp, data, gray, seed):
                yield f"{prefix} {line}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
