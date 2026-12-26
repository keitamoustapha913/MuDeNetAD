"""Independently count packed predictions and verify direct and histogram decisions."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .agreement_inspector import STARTS, vote
from .agreement_weight import analysis
from .detail_progress import comparison
from .start_votes import histogram
from .substance_results import read, summarize
from .warning_cache import paths, score, unpack
from .warning_cache import read as image


def verify(root, main, extra, offset=0):
    base = comparison(Path("."))[0]
    direct = {}
    data = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                lzma.open((main if i < 2 else extra) / f"{s + offset}.bin.xz", "rb")
            )
            for i, s in enumerate(STARTS)
        ]
        for path in paths(root):
            key = path.parent.name + "/" + path.stem
            shape = image(path).shape[:2]
            masks = [
                unpack(stream.read((int(np.prod(shape)) + 7) // 8), shape)
                for stream in streams
            ]
            output = vote(masks)
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if key in direct or int(truth.sum()) != base["42"][key][0]:
                raise ValueError("Different image set or annotations")
            direct[key] = score(output, truth)
            data[key] = histogram(masks, truth)
        if (
            any(stream.read(1) for stream in streams)
            or direct.keys() != base["42"].keys()
        ):
            raise ValueError("Unmatched predictions")
    if analysis(data)["median_0.4"] != direct:
        raise ValueError("Direct and histogram counts disagree")
    return data, direct


if __name__ == "__main__":
    offset = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    data, direct = verify(*map(Path, sys.argv[1:4]), offset)
    if not offset:
        if data != read(Path("normal_parts_detail_votes.json.xz")):
            raise ValueError("Mismatched first group")
    else:
        with lzma.open(f"normal_parts_agreement_{offset}.json.xz", "xt") as f:
            json.dump(data, f)
    print(len(direct), summarize(direct))
