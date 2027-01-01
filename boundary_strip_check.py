import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from boundary_strip import learn, proposals
from completion_check import inspect_archive

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    nets = [learn(roots[:3], seed, m) for m in (False, True)]

    def review(im, mask, refs):
        return proposals(nets, im, mask)

    for i, root in enumerate(roots):
        p, s, updates = inspect_archive(
            Path(f".artifacts/five/completion-42-{i}.xz"), roots, review
        )
        if p != root.name or s != 42:
            raise ValueError("Invalid archive")
        print(
            json.dumps(
                [
                    p,
                    {
                        k: [v for v in methods.values()]
                        for k, methods in updates.items()
                    },
                ],
                separators=(",", ":"),
            ),
            flush=True,
        )
