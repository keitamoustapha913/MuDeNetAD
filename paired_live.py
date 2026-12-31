"""Measure the baseline and the combined learned inspector on the same scenes."""

import argparse
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from learned_composition import Inspector, signature
from localization_metrics import load_mask
from normal_parts import live_layout, live_resume
from normal_parts.data import read
from normal_parts.live_evaluate import report
from normal_parts.logical_scan_check import count


def write(path, tag, raw):
    live_resume.save(path, live_resume.checksum(path, tag, raw) + b"\n" + raw)


def checked(path, tag):
    check, raw = path.read_bytes().split(b"\n", 1)
    if check != live_resume.checksum(path, tag, raw):
        raise ValueError(f"Invalid checkpoint {path}")
    return raw


def coordinates(a):
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or not np.isfinite(a[..., :2]).all()
        or np.isnan(a).any()
        or np.isposinf(a).any()
    ):
        raise ValueError("Invalid transfer landmarks")
    return a


def source(root, seed, path, tag):
    if not path.exists():
        train = coordinates(live_layout.prepare(root, seed)[1]["train"])
        buf = io.BytesIO()
        np.save(buf, train, allow_pickle=False)
        write(path, tag, buf.getvalue())
    return coordinates(np.load(io.BytesIO(checked(path, tag)), allow_pickle=False))


def compare(scene, model, image):
    # install() returns the original scene unless a new grid was fitted.
    updated = model.material
    original = updated if updated.scene is scene else replace(updated, scene=scene)
    base, shift, absence, material = original.paired(image)
    combined = model.predict(image) if updated.scene is not scene else material
    if updated.scene is scene and model.partner is not None and material.any():
        combined = model.partner.options(image).get("depth", material)
    return base, shift, absence, material, combined


def measure(root, keys, scene, model):
    rows = {}
    changed = []
    for key in keys:
        group, stem = key.split("/")
        p = root / "test" / group / (stem + ".png")
        image = read(p)
        masks = compare(scene, model, image)
        truth = (
            np.zeros(image.shape[:2], bool)
            if group == "good"
            else load_mask(root, group, p, image.shape[:2])
        )
        first = count(masks[0], truth)
        same = [np.array_equal(m, masks[0]) for m in masks]
        rows[key] = [
            first if ok else count(m, truth) for ok, m in zip(same, masks, strict=True)
        ]
        if not all(same):
            changed.append([key, [i for i, ok in enumerate(same) if not ok]])
    return {"rows": rows, "changed": changed}


METHODS = ("base", "shift", "absence", "material", "combined")


def summarize(results):
    return {
        name: report(
            {
                root: {k: v[i] for k, v in d["rows"].items()}
                for root, d in results.items()
            }
        )
        for i, name in enumerate(METHODS)
    }


def identity(roots, seed):
    state, products = signature(roots, seed)
    return state + b"\n" + Path(__file__).read_bytes(), products


def run(roots, seed, folder, indices):
    roots = [r.resolve() for r in roots]
    if len(roots) < 2 or len({r.name for r in roots}) != len(roots):
        raise ValueError("Distinct collections required")
    if len(set(indices)) != len(indices) or any(
        i < 0 or i >= len(roots) for i in indices
    ):
        raise ValueError("Invalid selection")
    folder.mkdir(parents=True, exist_ok=True)
    tag, products = identity(roots, seed)
    header = folder / "identity"
    if header.exists():
        if header.read_bytes() != tag:
            raise ValueError("Inputs changed")
    elif any(folder.iterdir()):
        raise ValueError("Expected empty directory")
    else:
        live_resume.save(header, tag)
    results = {}
    for i, root in enumerate(roots):
        path = folder / f"product-{i}.json"
        if path.exists():
            payload = json.loads(checked(path, tag))
            if list(payload["rows"]) != products[i]["keys"] or any(
                len(v) != len(METHODS) for v in payload["rows"].values()
            ):
                raise ValueError("Incomplete measurements")
            results[root.name] = payload
    for i in indices:
        root = roots[i]
        if root.name in results:
            continue
        print("Preparing", root.name, file=sys.stderr, flush=True)
        prepared = [None] * len(roots)
        prepared[i] = live_layout.prepare(root, seed)
        for j, r in enumerate(roots):
            path = folder / f"landmarks-{j}.npy"
            if j == i:
                buf = io.BytesIO()
                np.save(buf, coordinates(prepared[i][1]["train"]), allow_pickle=False)
                if path.exists() and checked(path, tag) != buf.getvalue():
                    raise ValueError("Training landmarks changed")
                write(path, tag, buf.getvalue())
            else:
                prepared[j] = (None, {"train": source(r, seed, path, tag)})
        print("Fitting", root.name, file=sys.stderr, flush=True)
        scene = live_resume.fit_one(roots, prepared, seed, i)
        model = Inspector.fit(scene, root, seed)
        print("Inspecting", root.name, file=sys.stderr, flush=True)
        result = measure(root, products[i]["keys"], scene, model)
        del scene, model, prepared
        summarize({root.name: result})
        if identity(roots, seed)[0] != tag:
            raise ValueError("Inputs changed during evaluation")
        write(
            folder / f"product-{i}.json",
            tag,
            json.dumps(result, allow_nan=False).encode(),
        )
        results[root.name] = result
        print("Saved", root.name, len(result["rows"]), file=sys.stderr, flush=True)
    if len(results) == len(roots):
        return summarize(results)
    return {
        "completed": list(results),
        "remaining": [r.name for r in roots if r.name not in results],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--indices", type=int, nargs="*")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    indices = range(len(args.roots)) if args.indices is None else args.indices
    print(json.dumps(run(args.roots, args.seed, args.folder, indices), allow_nan=False))
