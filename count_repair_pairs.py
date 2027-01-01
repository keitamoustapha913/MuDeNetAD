"""Hold every queried region fixed and change only the rest of the photo."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from count_repair import Fields
from masked_inventory import BLOCKS, encode, inventory, patches, vocabulary
from masked_partition import learned
from normal_parts.data import read


@torch.no_grad()
def intervention(model, counts):
    genuine = (model(counts).sigmoid() * counts).sum(-1)
    alternative = []
    for i in range(BLOCKS):
        swapped = counts.roll(1, 0)
        swapped[:, i] = counts[:, i]
        alternative.append((model(swapped)[:, i].sigmoid() * counts[:, i]).sum(-1))
    other = torch.stack(alternative, 1)
    delta = other - genuine
    return [
        delta.numel(),
        int((delta > 0).sum()),
        int((delta == 0).sum()),
        float(genuine.mean()),
        float(other.mean()),
    ]


def check(root, seed):
    def bank(split):
        return torch.stack(
            [patches(read(p)) for p in sorted((root / split / "good").glob("*.png"))]
        )

    normal = bank("train")
    centers = vocabulary(normal, seed)
    order = learned(normal, seed)

    def group(x):
        labels = encode(x, centers)
        return labels.flatten(1)[:, order].reshape_as(labels)

    models = Fields(group(normal), seed).models
    valid = inventory(group(bank("validation")))
    return [root.name, seed, *[intervention(net, valid) for net in models]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        print(json.dumps(check(Path(sys.argv[1]), seed)), flush=True)
