"""Evaluate whole-part and repeated-section boundaries."""

import argparse
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_contacts import Contacts
from .shared_hidden_end import Completion
from .shared_link_profile import Profiles
from .shared_link_tips import TipStudy
from .shared_link_trace import Links
from .shared_pair_selection import Surplus
from .shared_part_boundary import Study
from .shared_part_rows import Rows
from .shared_part_split import Splits
from .shared_texture_body import Body
from .shared_thick_parts_report import evaluate

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        saved = {}

        def capture(seed, path, outputs, root=root, saved=saved):
            for method in ("boundary_shift", "boundary_pitch"):
                if method in outputs:
                    key = path.relative_to(root).as_posix()
                    data = np.packbits(outputs[method]).tobytes().hex()
                    saved.setdefault((method, seed), []).append(
                        f"{root.name} {seed} {key} {data}\n"
                    )

        for line in evaluate(
            root,
            Completion,
            Body,
            Rows,
            Links,
            Contacts,
            Surplus,
            (Splits, TipStudy, Profiles, Study),
            capture=capture if args.out else None,
        ):
            print(line, flush=True)
        for (method, seed), lines in saved.items():
            dest = args.out / f"shared_{method}_{root.name}_{seed}.txt.xz"
            with lzma.open(dest, "xt") as stream:
                stream.writelines(lines)
