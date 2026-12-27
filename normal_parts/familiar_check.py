"""Recompute candidate masks before comparing features on held-out good photos."""

import numpy as np

from .data import read
from .familiar import prepare, score


def evaluate(nets, root, record):
    paths = sorted(root.glob("train/good/*.png"))
    models, bank = prepare(nets, [read(p) for p in paths[:: max(1, len(paths) // 48)]])
    cuts = record["cuts"]
    val = [
        score(models, bank, read(p), cuts)
        for p in sorted(root.glob("validation/good/*.png"))
    ]
    images = {}
    for k, (_, ratios, pairs) in record["images"].items():
        if max(ratios) <= 1 or not pairs[1][1]:
            continue
        r, u, c, d = score(models, bank, read(root / "test" / (k + ".png")), cuts)
        if not np.allclose(r, ratios) or [int(u.sum()), int(c.sum())] != [
            v[1] for v in pairs
        ]:
            raise ValueError("Different neural proposal")
        images[k] = d
    return {"cal": [d for _, _, _, d in val], "images": images}


if __name__ == "__main__":
    import argparse
    import json
    import lzma
    from pathlib import Path

    import cv2 as cv
    import torch

    from .flank import bank, learn, nick
    from .flank_results import read as archive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--peer", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for name, seeds in [("pair", (42, 7)), ("fresh", (13, 31))]:
        records = archive(Path(f"normal_parts_flank_{name}.xz"))
        nets = [learn(bank(args.roots, s), s, damage=nick) for s in seeds]
        for root in args.roots:
            data = records[root.name]
            if args.peer:
                data["cuts"].reverse()
                for _, ratios, _ in data["images"].values():
                    ratios.reverse()
            if any(max(r) > 1 and p[1][1] for _, r, p in data["images"].values()):
                result = evaluate(nets[::-1] if args.peer else nets, root, data)
                with lzma.open(args.folder / f"{name}_{root.name}.xz", "wt") as f:
                    json.dump(result, f, allow_nan=False)
