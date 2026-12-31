"""Learn an order-independent compatibility score for aligned component pairs."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import endpoint_direction as ed
from . import length_alignment as la
from .data import read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


class Compatibility(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(1, 8, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(12 * 5 * 15, 16),
        )
        self.compare = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, pairs):
        a, b = self.encode(pairs.flatten(0, 1)).reshape(len(pairs), 2, -1).unbind(1)
        return self.compare(torch.cat([a + b, abs(a - b)], 1)).flatten()


@torch.random.fork_rng(devices=[])
def fit(bank, seed, hard=None):
    torch.manual_seed(seed)
    x = [torch.tensor(b, dtype=torch.float32)[:, None] / 128 - 1 for b in bank]
    if len(x) != 2 or min(map(len, x)) < 2:
        raise ValueError("Need examples of both components")
    net = Compatibility()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(250):
        # Balance each individual appearance across both targets.
        def sample(label):
            row = x[label]
            return row[torch.randint(len(row), (32,))]

        a, b, c, d = sample(0), sample(1), sample(0), sample(1)
        first = torch.cat([a, b, a, b])
        second = torch.cat([d, c, c, d])
        pairs = torch.stack([first, second], 1)
        if hard is not None:
            # Replace a quarter of compatible examples with real healthy
            # pairs whose outlines suggested a duplicate.
            pairs[:16] = hard[torch.randint(len(hard), (16,))]
        score = net(pairs + torch.randn_like(pairs) * 0.06)
        loss = nn.functional.binary_cross_entropy_with_logits(
            score, torch.arange(len(score)).ge(len(score) // 2).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def observe(im, rows, sizes, reference):
    items = ed.groups(rows, sizes, levels=2)
    if len(items) != 2 or items[0][0] != items[1][0]:
        return None
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    poses = [la.align(gray, rows[ids], sizes, reference) for _, ids in items]
    centers = [
        o + a * sizes[k] / 2 for (_, o, a, _), (k, _) in zip(poses, items, strict=True)
    ]
    if np.linalg.norm(centers[0] - centers[1]) <= 0.32 * sizes.min():
        return None
    patches = np.stack([q[-1] for q in poses])
    x = torch.tensor(patches, dtype=torch.float32)[None, :, None] / 128 - 1
    return x, items


class Inspector:
    @classmethod
    def learn(cls, root):
        def images(split):
            for path in sorted((root / split / "good").glob("*.png")):
                yield read(path)

        return cls._fit(ed.prepare(root), images("train"), images("validation"))

    @classmethod
    def fit(cls, train, valid, *, seeds=SEEDS):
        from .length_continuity import prepare_sample

        return cls._fit(prepare_sample(list(train[::3])), train, valid, seeds=seeds)

    @classmethod
    def _fit(cls, data, train, valid, *, seeds=SEEDS):
        if data is None:
            return {}
        images, rows, sizes, sets, reference, span = data
        training = ed.examples(images, rows, sizes)
        bank = la.bank_for(images, rows, sizes, (0, 1))
        if training is None or bank is None:
            return {}
        models = {}
        for seed in seeds:
            learned = ed.learn(sets, len(sizes), seed)
            if learned is None or learned[1] != 2:
                return {}
            model = cls()
            model.sizes, model.reference, model.span = sizes, reference, span
            model.inventory = learned[0]
            model.direction = ed.fit(*training, seed)
            models[seed] = model
        samples = [[], []]
        hard = []
        for split, batch in (("train", train), ("validation", valid)):
            for im in batch:
                row = observe(
                    im, ed.ext.proposals(im, min_ratio=1.65), sizes, reference
                )
                if row is not None:
                    samples[row[1][0][0]].append(row[0])
                    if split == "train":
                        hard.append(row[0])
        if not all(samples):
            return {}
        for seed, model in models.items():
            model.net = fit(bank, seed, torch.cat(hard) if hard else None)
            with torch.no_grad():
                model.limit = [
                    max(0.0, max(model.net(x).item() for x in group))
                    for group in samples
                ]
            model.samples = list(map(len, samples))
        return models

    @torch.no_grad()
    def propose(self, im):
        rows = ed.ext.proposals(im, min_ratio=1.65)
        sample = observe(im, rows, self.sizes, self.reference)
        if sample is None:
            return None
        x, items = sample
        score = self.net(x).item()
        kind = items[0][0]
        if score <= self.limit[kind]:
            return None
        labels = [k for k, _ in items]
        targets = (
            self.inventory(ed.contexts(labels, len(self.sizes))[0]).argmax(1).tolist()
        )
        if labels == targets or len(set(labels)) != 1:
            return None
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        poses = []
        for k, ids in items:
            ratio = self.sizes[k] / self.sizes.min()
            o, a = ed.poses_for(rows[ids], self.sizes)
            p = ed.crop(gray, o, a, self.sizes.min())
            sim = ed.correlation(p, self.reference[k], ratio)
            poses.append((o, a, ed.rank(p, sim, ratio, self.direction)))
        pair = ed.joint(poses, self.sizes, labels[0], 1)
        if pair is None:
            return None
        return (
            kind,
            score,
            ed.render(pair, self.sizes, labels, targets, self.span, gray.shape),
        )

    def predict(self, im, previous):
        if previous.any():
            return previous
        result = self.propose(im)
        return previous if result is None else result[2]


def record(root):
    models = Inspector.learn(root)
    if not models:
        return None
    result = {str(s): [m.samples, m.limit, {}] for s, m in models.items()}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            for s, m in models.items():
                proposal = m.propose(im)
                if proposal is None:
                    continue
                kind, score, mask = proposal
                truth = (
                    np.zeros_like(mask)
                    if group == "good"
                    else load_mask(root, group, path, mask.shape)
                )
                result[str(s)][2][group + "/" + path.stem] = [
                    kind,
                    score,
                    *count(mask, truth),
                ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots}, allow_nan=False
        )
    )
