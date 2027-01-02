"""Compare support rules on real and simulated role changes."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from localization_metrics import load_mask

from .data import read
from .shared_pigment_report import grid, recount
from .shared_territories import Territories
from .shared_texture_consistency_report import add
from .shared_tile_review import Previous, at, isolated, tally


def samples(model, x, seed):
    """Replace a rectangle with learned roles from another shifted healthy view."""
    q = at.profiles(model.encoder, x)
    rng = np.random.default_rng(seed)
    truth = np.zeros((len(q), 32, 32), bool)
    for m in truth:
        h, w = rng.integers(2, 17, 2)
        i, j = rng.integers(0, [33 - h, 33 - w])
        m[i : i + h, j : j + w] = True
    target = torch.tensor(truth.reshape(len(q), -1))
    mixed = torch.where(
        target[:, :, None], q.roll(1, 0).roll(int(rng.integers(1, 1024)), 1), q
    )
    return tally.infer(model.segmenter, model.ref, mixed), target


def features(z):
    """Measure peak, total evidence and concentration at several scales."""
    x = z.reshape(-1, 1, 32, 32)
    return torch.cat(
        [
            z.max(1).values[:, None],
            torch.stack([(z - u).relu().sum(1) for u in [0, 0.05, 0.1, 0.2, 0.4]], 1),
            torch.stack(
                [F.avg_pool2d(x, n, 1).flatten(1).max(1).values for n in [2, 3, 5, 8]],
                1,
            ),
        ],
        1,
    )


@dataclass
class Comparison:
    model: tally.Composition
    net: torch.nn.Module
    avg: torch.Tensor
    std: torch.Tensor
    limit: float
    peak: float

    @classmethod
    @torch.random.fork_rng(devices=[])
    def fit(cls, model, valid, seed):
        if len(valid) < 2:
            return None
        torch.manual_seed(seed)
        healthy = model.fields(valid)[0]
        neg = features(healthy)
        positives = []
        for j in range(5):
            (z, _), m = samples(model, valid, 411 + j)
            selected = ((z > 0.1) & m).any(1)
            if selected.any():
                positives.append(features(z[selected]))
        if not positives:
            return None
        x = torch.cat([neg, *positives])
        avg = x.mean(0)
        std = x.std(0).clamp(min=0.001)
        y = (torch.arange(len(x)) >= len(neg)).float()
        x = (x - avg) / std
        net = torch.nn.Linear(x.shape[1], 1)
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(400):
            loss = F.binary_cross_entropy_with_logits(net(x).flatten(), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return cls(
            model,
            net.eval(),
            avg,
            std,
            net(x[: len(neg)]).detach().max().item(),
            healthy.max().item(),
        )

    @torch.no_grad()
    def decisions(self, z):
        return {
            "joint": tally.mass(z) > self.model.mass_limit,
            "peak": z.amax(1) > self.peak,
            "linear": self.net((features(z) - self.avg) / self.std).flatten()
            > self.limit,
        }

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "disabled", "linear", "peak", "joint"), prior)
        if not prior.any() or prior.all():
            return result
        z, d = self.model.fields(torch.from_numpy(at.patches(image))[None])
        tiles = self.model.masks(z, d)[0].numpy()
        if not tiles.any():
            return result
        coarse = tiles[at.index_map(prior.shape)]
        if not isolated(prior, coarse):
            return result
        result["disabled"] = prior & ~coarse
        for name, keep in self.decisions(z).items():
            if not keep.item():
                result[name] = result["disabled"]
        return result


def challenge(check, held, seed, name):
    model = check.model
    (z, d), target = samples(model, held, 384)
    clean, dist = model.fields(held)
    base = model.masks(z, d)
    alarms = model.masks(clean, dist).any(1)
    keep = check.decisions(z)
    quiet = check.decisions(clean)
    for method in ("prior", "linear", "peak", "joint"):
        m = base if method == "prior" else base & keep[method][:, None]
        fired = alarms if method == "prior" else alarms & quiet[method]
        print(
            seed,
            name,
            method,
            len(held),
            int(fired.sum()),
            int(m.any(1).sum()),
            int((m & target).any(1).sum()),
            file=sys.stderr,
            flush=True,
        )


def run(roots, seed, caches=None, *, audit=None):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    previous = {
        row[1]: " ".join(row[3:9])
        for row in (
            line.split()
            for line in Path(f"shared_edge_depth_{seed}.txt").read_text().splitlines()
        )
        if row[2] in ("joint", "unchanged")
    }
    if previous.keys() != {r.name for r in roots}:
        raise ValueError("Unexpected product list")
    images = [
        np.stack([read(p) for p in sorted(r.glob("train/good/*.png"))[:96]])
        for r in roots
    ]
    banks = [grid(a) for a in images]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        sources = [x for i, x in enumerate(banks) if i != j]
        encoder = at.train(sources, seed)
        if Territories.learn(encoder, images[j], valid) is not None:
            print(seed, root.name, "unchanged", previous[root.name], flush=True)
            continue
        val = grid(valid)
        model = tally.Composition.fit(encoder, sources, banks[j], val, seed)
        checks = Comparison.fit(model, val, seed)
        if checks is None:
            raise ValueError("Insufficient calibration data")
        held = grid(read(p) for p in sorted(root.glob("train/good/*.png"))[96:])
        challenge(checks, held, seed, root.name)
        if caches is None:
            inspector = Previous.learn(
                [x for i, x in enumerate(images) if i != j], images[j], valid, seed
            )
        rows = {}
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            key = str(path.relative_to(root))
            if caches is None:
                prior = inspector.predict(im)
            else:
                prior = (
                    np.unpackbits(
                        caches[root.name][key], count=im.shape[0] * im.shape[1]
                    )
                    .reshape(im.shape[:2])
                    .astype(bool)
                )
            label = path.parent.name
            truth = (
                load_mask(root, label, path, im.shape[:2])
                if label != "good"
                else np.zeros_like(prior)
            )
            outputs = checks.options(im, prior)
            add(rows, label, truth, outputs)
            if audit is not None:
                audit(root.name, key, checks, im, truth, outputs)
        if recount(rows["prior"]) != previous[root.name]:
            raise ValueError((root.name, recount(rows["prior"]), previous[root.name]))
        for key, row in rows.items():
            logical = [e for e in row if e[0] == "logical_anomalies"]
            mean_logical = np.mean([200 * h / (a + p) for _, a, h, p in logical])
            damage = [e for e in row if e[0] == "structural_anomalies"]
            avg = np.mean([200 * h / (a + p) for _, a, h, p in damage])
            wrong = sum(h == 0 and p > 0 for _, a, h, p in damage)
            print(
                seed,
                root.name,
                key,
                recount(row),
                f"{avg:.3f}",
                wrong,
                f"{mean_logical:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
