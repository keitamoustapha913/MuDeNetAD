"""Fit one stroke model across the eligible normal collections and recount masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_glyph import Inspector, Reference, learn


def reference(root):
    return Reference.learn(
        *[load_normals(root / g / "good") for g in ("train", "validation")]
    )


def collect(roots):
    references = {}
    for root in roots:
        ref = reference(root)
        print(root.name, ref and (ref.kernel.shape, ref.xy, ref.cutoff), flush=True)
        if ref is not None:
            references[root] = ref
    results = {r.name: None for r in roots}
    if not references:
        return results
    examples = {r: ref.examples(42) for r, ref in references.items()}
    models = {str(s): learn(list(examples.values()), s) for s in (42, 7)}
    for root, ref in references.items():
        others = [v for r, v in examples.items() if r != root]
        controls = {"direct": None, **models}
        if others:
            controls.update({"transfer" + str(s): learn(others, s) for s in (42, 7)})
        inspector = Inspector.calibrate(ref, controls)
        rows = {key: {} for key in controls}
        rows.update(
            {"uncapped" + key: {} for key, net in controls.items() if net is not None}
        )
        for p in sorted(root.glob("test/*/*.png")):
            for tag, m in inspector.options(read(p)).items():
                rows[tag].update(recount([p], root, [m]))
        print(
            root.name,
            inspector.limits,
            {k: len(v) for k, v in rows.items()},
            flush=True,
        )
        results[root.name] = rows
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect([Path(p) for p in sys.argv[1:]]) != archive("site_glyph_full"):
        raise ValueError("Different recurrent detail predictions")
