"""Check pair scores with the same held-out appearances on both sides."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import pair_compatibility as pc


def exchange(patches):
    if len(patches) < 2:
        raise ValueError("Need two distinct source photographs")
    a, b = patches.unbind(1)
    c, d = a.roll(1, 0), b.roll(1, 0)
    return torch.stack(
        [torch.stack([x, y], 1) for x, y in ((a, d), (b, c), (a, c), (b, d))]
    )


@torch.no_grad()
def audit(net, patches):
    pairs = exchange(patches)
    x = pairs.flatten(0, 1)
    scores = net(x)
    torch.testing.assert_close(scores, net(x.flip(1)), rtol=0, atol=0)
    return (scores.reshape(4, -1) > 0).sum(1).tolist()


def check(root):
    models = pc.Inspector.learn(root)
    if not models:
        return
    m = next(iter(models.values()))
    patches = []
    for path in sorted(root.glob("validation/good/*.png")):
        im = pc.read(path)
        r = pc.ed.ext.proposals(im, min_ratio=1.65)
        items = sorted(pc.ed.groups(r, m.sizes), key=lambda q: q[0])
        if [k for k, _ in items] != [0, 1]:
            continue
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        patches.append(
            [pc.la.align(gray, r[ids], m.sizes, m.reference)[-1] for _, ids in items]
        )
    x = torch.tensor(np.stack(patches), dtype=torch.float32)[:, :, None] / 128 - 1
    for seed, model in models.items():
        print(root.name, seed, len(x), audit(model.net, x), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in parser.parse_args().roots:
        check(root)
