"""Score alternate masks on archived upstream predictions across five products."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import examples, train
from curved_consensus_audit import records
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score, unpack
from outline_correspondence import collect, fit
from outline_edit import PatchOutline, boundary_edits, options


def run(roots, index, seed, boundary=False):
    root = roots[index]
    tables = records(42)
    if len(roots) != 5 or set(tables) != {r.name for r in roots}:
        raise ValueError("Different products")
    table = tables[root.name]
    matcher = fit(
        np.concatenate([collect(r / "train/good", seed) for r in roots if r != root]),
        seed,
        True,
    )
    model = PatchOutline(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    net = (
        train(examples([r for r in roots if r != root], seed), seed)
        if boundary
        else None
    )
    results = {}
    deltas = {}
    with lzma.open(f".artifacts/five/completion-42-{index}.xz", "rb") as f:
        name, source, order = json.loads(f.readline())
        if name != root.name or source != 42 or sorted(order) != sorted(table):
            raise ValueError("Different archive")
        for k in order:
            path = root / "test" / (k + ".png")
            image = read(path)
            shape = image.shape[:2]
            prior = unpack(f.read((int(np.prod(shape)) + 7) // 8), shape)
            region = model.propose(image, prior)
            edits = options(matcher, prior, region) if region is not None else {}
            proposals = boundary_edits(net, image, prior, region) if boundary else {}
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if score(prior, truth) != table[k]:
                raise ValueError(k)
            if proposals:
                diffs = []
                for method in ("strict", "both", "strict_vote", "both_vote"):
                    mask = proposals.get(method, prior)
                    _, hit, size = score(mask, truth)
                    diffs.extend([hit - table[k][1], size - table[k][2]])
                if any(diffs):
                    deltas[k] = diffs
            if edits:
                # The intersection and proposal counts also determine the union.
                _, hit, size = score(region, truth)
                _, shared, common = score(prior & region, truth)
                results[k] = [hit, size, shared, common, int("match" in edits)]
        if f.read(1):
            raise ValueError("Extra masks")
    output = [name, seed, len(table), results]
    if boundary:
        if output != json.loads(Path(f"outline_edit_{seed}_{index}.txt").read_text()):
            raise ValueError("Different second outline")
        return [name, seed, len(table), deltas]
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(
                list(map(Path, sys.argv[3:8])),
                int(sys.argv[1]),
                int(sys.argv[2]),
                sys.argv[8:] == ["--boundary"],
            ),
            separators=(",", ":"),
        )
    )
