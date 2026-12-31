"""One live scene with learned separator, material and attachment reviews."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import torch

from attachment_depth import Depth
from divider_presence import install
from material_pair import MaterialInspector, identity
from normal_parts import live_layout, live_resume
from normal_parts.data import load_normals
from normal_parts.live_evaluate import report
from normal_parts.live_inventory_check import measure


@dataclass
class Inspector:
    material: MaterialInspector
    partner: Depth | None

    @classmethod
    def fit(cls, scene, root, seed):
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        scene = install(scene, train, valid, seed)
        partner = Depth.fit(train, seed)
        if partner is not None and any(partner.options(im) for im in valid):
            partner = None
        del train, valid
        return cls(MaterialInspector.fit(scene, root, seed), partner)

    def predict(self, image):
        prior = self.material.predict(image)
        if self.partner is None or not prior.any():
            return prior
        # The attachment model works in the input frame, after scene restoration.
        return self.partner.options(image).get("depth", prior)


def signature(roots, seed):
    state, products = identity(roots, seed)
    base = Path(__file__).resolve().parent
    modules = [
        "learned_composition",
        "attachment_depth",
        "partner_outline",
        "divider_presence",
        "divider_motion",
        "divider_edges",
    ]
    code = live_resume.digest([base / (m + ".py") for m in modules], base)
    return json.dumps([json.loads(state), code], sort_keys=True).encode(), products


def run(roots, seed, directory):
    roots = [r.resolve() for r in roots]
    if len(roots) < 2 or len({r.name for r in roots}) != len(roots):
        raise ValueError("Need distinct collections for transfer")
    directory.mkdir(parents=True, exist_ok=True)
    tag, products = signature(roots, seed)
    header = directory / "manifest.json"
    if header.exists():
        if header.read_bytes() != tag:
            raise ValueError("Checkpoint inputs changed")
    elif any(directory.iterdir()):
        raise ValueError("Expected empty directory")
    else:
        live_resume.save(header, tag)
    results = {}
    paths = [directory / f"counts-{i}.json" for i in range(len(roots))]
    for root, path, product in zip(roots, paths, products, strict=True):
        if not path.exists():
            continue
        checksum, raw = path.read_bytes().split(b"\n", 1)
        if checksum != live_resume.checksum(path, tag, raw):
            raise ValueError("Damaged counts")
        rows = json.loads(raw)
        if list(rows) != product["keys"]:
            raise ValueError("Incomplete measurements")
        results[root.name] = rows
    if len(results) < len(roots):
        # Rebuild all healthy landmarks on resume. Never serialize unavailable scores.
        prepared = [live_layout.prepare(root, seed) for root in roots]
        for i, root in enumerate(roots):
            if root.name in results:
                continue
            print("Fitting", root.name, file=sys.stderr, flush=True)
            scene = live_resume.fit_one(roots, prepared, seed, i)
            inspector = Inspector.fit(scene, root, seed)
            rows = measure(root, inspector)
            del scene, inspector
            if list(rows) != products[i]["keys"]:
                raise ValueError("Incomplete measurements")
            report({root.name: rows})
            raw = json.dumps(rows, allow_nan=False).encode()
            path = paths[i]
            live_resume.save(path, live_resume.checksum(path, tag, raw) + b"\n" + raw)
            results[root.name] = rows
            print("Saved", root.name, len(rows), file=sys.stderr, flush=True)
        if signature(roots, seed)[0] != tag:
            raise ValueError("Inputs changed during evaluation")
    return report(results)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(list(map(Path, sys.argv[3:])), int(sys.argv[2]), Path(sys.argv[1])),
            allow_nan=False,
        )
    )
