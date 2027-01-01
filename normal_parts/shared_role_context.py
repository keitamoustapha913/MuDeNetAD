"""Predict the spatial support of learned appearance groups from one another."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from . import shared_atlas as atlas
from . import shared_context_tiles as context
from .shared_atlas_report import batch, testset
from .shared_pigment_report import recount


def inventory(z, n):
    b = len(z)
    side = 32 // n
    return (
        z.reshape(b, n, side, n, side, 16)
        .mean((2, 4))
        .flatten(1, 2)
        .transpose(1, 2)
        .sqrt()
    )


@torch.no_grad()
def estimates(z, ref, n, net):
    bank = inventory(ref, n)
    scale, rel = context.relations(bank)
    d = context.distances(inventory(z, n), bank) / scale[:, None, None]
    weights = context.attend(d, rel, net)
    return (weights @ ref.permute(2, 0, 1)).permute(1, 2, 0)


def quantity(z, p):
    # Project excess onto observed support and shortage onto expected support.
    diff = z.mean(1).sqrt() - p.mean(1).sqrt()
    return (diff[:, None].square() * torch.where(diff[:, None] > 0, z, p)).sum(2)


def evaluate(err, n, y, g, area):
    val = err[:n]
    scale = val.mean(0) + 0.025
    scores = err / scale
    scores[:n] = val / ((val.sum(0) - val) / (n - 1) + 0.025)
    low = torch.quantile(scores[:n], 0.99)
    mass = (scores - low).relu().sum(1)
    masks = ((scores[n:] > low) & (mass[n:, None] > mass[:n].max())).numpy()
    rows = list(zip(g, y.sum(1), (masks * y).sum(1), masks @ area, strict=True))
    return f"{val.mean():.6f} {recount(rows)}"


def run(roots):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    banks = [batch(sorted((r / "train/good").glob("*.png"))[:96]) for r in roots]
    models = []
    for seed in [42, 7]:
        encoder = atlas.train(banks, seed, slots=16)
        refs = [atlas.profiles(encoder, x) for x in banks]
        nets = {n: context.learn([inventory(r, n) for r in refs], seed) for n in [1, 4]}
        models.append((seed, encoder, refs, nets))
    for j, root in enumerate(roots):
        valid = batch(sorted((root / "validation/good").glob("*.png")))
        x, y, g, area = testset(root)
        for seed, encoder, refs, nets in models:
            z = atlas.profiles(encoder, torch.cat([valid, x]))
            ref = refs[j]
            for name, n, net in [
                ("mean", 0, None),
                ("amount", 1, nets[1]),
                ("uniform", 4, None),
                ("learned", 4, nets[4]),
            ]:
                p = estimates(z, ref, n, net) if n else ref.mean(0, keepdim=True)
                for tag, err in [
                    ("map", (z.sqrt() - p.sqrt()).square().sum(2)),
                    ("size", quantity(z, p)),
                ]:
                    yield f"{seed} {root.name} {name} {tag} " + evaluate(
                        err, len(valid), y, g, area
                    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    result = []
    for line in run(list(map(Path, paths))):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_role_context_scores.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
