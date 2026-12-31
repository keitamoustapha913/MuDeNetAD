"""Learn evidence of a complete length from unordered samples of nearby axes."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import endpoint_direction, pose_shortfall
from . import pose_pair as pair
from .data import read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


class TraceNet(nn.Module):
    """Share a local classifier across the length and choose the best axis."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        parts = self.layer(x.unfold(-1, 5, 5)).squeeze(-1)
        # A smooth minimum lets several weak sections contribute gradients.
        return -torch.logsumexp(-parts, dim=-1).amin(-1)


def samples(gray, poses, sizes):
    return np.stack([pair.traces(gray, q, sizes) for q in poses[:2]])


def normalize(rows):
    return torch.as_tensor(np.stack(rows), dtype=torch.float32) / 128 - 1


@torch.random.fork_rng(devices=[])
def fit(x, y, seed, reverse):
    torch.manual_seed(seed)
    net = TraceNet()
    if reverse:
        with torch.no_grad():
            for param in net.layer[-1].parameters():
                param.neg_()
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(300):
        i = torch.randint(len(y), (24, 1))
        j = torch.randint(x.shape[1], (24, 64))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[i, j]), y[i[:, 0]])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = net(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        accuracy = (logits.gt(0) == y.bool()).float().mean()
    return net.eval(), float(loss), float(accuracy)


@torch.no_grad()
def score(models, x):
    return np.stack([net(x).amax(-1).numpy() for net in models], axis=-1)


def train(observations, axes, seed):
    rows = []
    labels = []
    for poses, traces in zip(observations, axes, strict=True):
        kinds = [q[0] for q in poses[:2]]
        if sorted(kinds) == [0, 1]:
            rows.extend(traces)
            labels.extend(kinds)
    if not labels:
        raise ValueError("No complete healthy pairs")
    x = normalize(rows)
    y = torch.tensor(labels, dtype=torch.float32)
    runs = [fit(x, y, seed, r) for r in (False, True)]
    nets = [r[0] for r in runs]
    normal = score(nets, normalize([a for a in axes if a is not None]))
    info = {
        "pairs": len(labels) // 2,
        "loss": [v[1] for v in runs],
        "accuracy": [v[2] for v in runs],
        "limits": normal.min(0).tolist(),
    }
    return nets, info


def learn(root, *, invert=False):
    trained = pose_shortfall.learn(root)
    if trained is None:
        return None
    observe, _, training, validation = trained
    images, rows, sizes, _, reference, span = pair.pose.prepare(root)
    examples = endpoint_direction.examples(images, rows, sizes)
    if examples is None:
        return None
    healthy = images + [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    fitted = {}
    for s in SEEDS:
        poses = [v[s] for v in training + validation]
        axes = [
            samples(cv.cvtColor(im, cv.COLOR_BGR2GRAY), v, sizes)
            if len(v) >= 2
            else None
            for im, v in zip(healthy, poses, strict=True)
        ]
        if invert:
            axes = [255 - a if a is not None else None for a in axes]
        nets, info = train(poses[: len(images)], axes[: len(images)], s)
        held = [v for v in axes[len(images) :] if v is not None]
        if not held:
            return None
        info["limits"] = np.minimum(
            info["limits"], score(nets, normalize(held)).min(0)
        ).tolist()
        fitted[s] = (nets, info, endpoint_direction.fit(*examples, s))
    return observe, sizes, reference, span, invert, fitted


def votes(values, info):
    flags = np.asarray(values) < info["limits"]
    return [bool(flags[0]), bool(flags[1]), bool(flags[np.argmin(info["loss"])])]


def propose(gray, poses, trained):
    _, sizes, reference, span, invert, fitted = trained
    scores = {}
    masks = {}
    for s, (nets, info, direction) in fitted.items():
        if len(poses[s]) < 2:
            continue
        raw = samples(gray, poses[s], sizes)
        x = normalize([255 - raw if invert else raw])
        scores[s] = score(nets, x)[0].tolist()
        if any(votes(scores[s], info)):
            masks[s] = pair.outlines(gray, poses[s], sizes, reference, span, direction)[
                -1
            ]
    return scores, masks


def inspector(root, seed):
    trained = learn(root)

    def predict(image, previous):
        if previous.any() or trained is None:
            return previous
        values, masks = propose(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY), trained[0](image), trained
        )
        if all(s in values and votes(values[s], trained[-1][s][1])[-1] for s in SEEDS):
            return masks[seed]
        return previous

    return predict


def record(root, trained):
    if trained is None:
        return None
    data = {"fit": {s: trained[-1][s][1] for s in SEEDS}, "test": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            scores, masks = propose(gray, trained[0](im), trained)
            areas = {}
            if masks:
                truth = (
                    np.zeros_like(gray, bool)
                    if group == "good"
                    else load_mask(root, group, path, gray.shape)
                )
                areas = {s: count(m, truth) for s, m in masks.items()}
            data["test"][group + "/" + path.stem] = [scores, areas]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--invert", action="store_true")
    args = parser.parse_args()
    roots = args.roots
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {r.name: record(r, learn(r, invert=args.invert)) for r in roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
