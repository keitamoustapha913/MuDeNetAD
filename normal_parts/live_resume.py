"""Checkpoint completed product measurements without serializing fitted models."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
import PIL
import scipy
import torch

from . import live_inventory, live_layout
from .live_inventory_check import measure
from .live_scene import fit_scenes
from .role_vacancy_check import GROUPS


def digest(paths, base):
    result = hashlib.sha256()
    for path in sorted(paths):
        result.update(str(path.relative_to(base)).encode() + b"\0")
        result.update(hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


def manifest(roots, seed):
    package = Path(__file__).resolve().parent
    code = [*package.rglob("*.py"), package.parent / "localization_metrics.py"]
    products = []
    for root in roots:
        files = []
        keys = []
        for folder in ("train/good", "validation/good"):
            files.extend((root / folder).glob("*.png"))
        for group in GROUPS:
            paths = sorted((root / "test" / group).glob("*.png"))
            if not paths:
                raise ValueError(f"No {group} photographs for {root}")
            files.extend(paths)
            for path in paths:
                keys.append(group + "/" + path.stem)
                if group != "good":
                    masks = root / "ground_truth" / group / path.stem
                    files.extend(
                        p
                        for p in masks.glob("*.png")
                        if not p.stem.endswith("_overlay")
                    )
        products.append(
            {"path": str(root), "digest": digest(files, root), "keys": keys}
        )
    return {
        "seed": seed,
        "code": digest(code, package.parent),
        "products": products,
        "versions": [
            sys.version,
            cv.__version__,
            np.__version__,
            torch.__version__,
            PIL.__version__,
            scipy.__version__,
        ],
    }


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def checksum(path, identity, data):
    return hashlib.sha256(identity + path.name.encode() + data).hexdigest().encode()


def save_rows(path, identity, rows, train):
    payload = {"counts": rows, "training": train.tolist(), "dtype": train.dtype.str}
    data = json.dumps(payload, allow_nan=False).encode()
    save(path, checksum(path, identity, data) + b"\n" + data)


def read_rows(path, identity, keys):
    saved, data = path.read_bytes().split(b"\n", 1)
    if saved != checksum(path, identity, data):
        raise ValueError(f"Damaged checkpoint {path}")
    payload = json.loads(data)
    rows = payload["counts"]
    if list(rows) != keys:
        raise ValueError(f"Incomplete photograph set in {path}")
    for counts in rows.values():
        if (
            not isinstance(counts, list)
            or len(counts) != 3
            or any(type(n) is not int or n < 0 for n in counts)
        ):
            raise ValueError(f"Invalid counts in {path}")
    train = np.asarray(payload["training"], dtype=payload["dtype"])
    if train.ndim != 3 or train.shape[-1] != 3 or not np.isfinite(train).all():
        raise ValueError(f"Invalid training landmarks in {path}")
    return rows, train


def fit_one(roots, prepared, seed, index):
    layouts = live_layout.fit_prepared(roots, prepared, seed, indices=[index])
    root = roots[index]
    inventories = live_inventory.assemble([root], [prepared[index]], layouts, seed)
    return fit_scenes([root], seed, _inventories=inventories)[0]


def resume(roots, seed, directory):
    roots = [Path(p).resolve() for p in roots]
    if len(roots) < 2 or len({p.name for p in roots}) != len(roots):
        raise ValueError("Need distinct collections for transfer")
    directory.mkdir(parents=True, exist_ok=True)
    identity = directory / "manifest.json"
    current = manifest(roots, seed)
    if identity.exists():
        if json.loads(identity.read_bytes()) != current:
            raise ValueError("Checkpoint inputs changed. Use a new directory.")
    else:
        if any(directory.iterdir()):
            raise ValueError("Expected an empty checkpoint directory")
        save(identity, json.dumps(current).encode())
    results = {}
    signature = identity.read_bytes()
    prepared = [None] * len(roots)
    paths = [directory / f"product-{i}.counts" for i in range(len(roots))]
    for i, root in enumerate(roots):
        if paths[i].exists():
            results[root.name], train = read_rows(
                paths[i], signature, current["products"][i]["keys"]
            )
            # Only training landmarks from other collections enter transfer.
            prepared[i] = (None, {"train": train})
            print("Verified", root.name, file=sys.stderr, flush=True)
    if len(results) < len(roots):
        for i, root in enumerate(roots):
            if prepared[i] is not None:
                continue
            print("Learning healthy landmarks", root.name, file=sys.stderr, flush=True)
            prepared[i] = live_layout.prepare(root, seed)
        for i, root in enumerate(roots):
            if root.name in results:
                continue
            print("Inspecting", root.name, file=sys.stderr, flush=True)
            rows = measure(root, fit_one(roots, prepared, seed, i))
            if list(rows) != current["products"][i]["keys"]:
                raise ValueError(f"Incomplete measurement for {root}")
            save_rows(paths[i], signature, rows, prepared[i][1]["train"])
            results[root.name] = rows
            print("Saved", root.name, len(rows), file=sys.stderr, flush=True)
        if current != manifest(roots, seed):
            raise ValueError(
                "Inputs changed during evaluation. Discard these checkpoints."
            )
    return {root.name: results[root.name] for root in roots}
