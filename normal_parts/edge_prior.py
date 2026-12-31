"""Recreate native detail masks where an exterior warning may replace an earlier one."""

import argparse
import base64
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import detail_scale as detail
from . import edge_agreement as edge
from .data import load_normals, read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .site_recess import Recess


def recover(root, archives, keys):
    wanted = {Path("test") / (k + ".png") for k in keys}
    paths = wanted | {
        p.relative_to(root)
        for f in ("train/good", "validation/good")
        for p in (root / f).glob("*.png")
    }
    features = {}
    for path, im in detail.source(root, archives / (root.name + ".tar.xz"), paths):
        if max(im.shape[:2]) <= 640:
            raise ValueError("Original images required for detail reconstruction")
        size = tuple(round(d * 640 / max(im.shape[:2])) for d in im.shape[1::-1])
        grid = tuple(round(d / 4) for d in size)
        features[path] = detail.detail(im, grid)
    if features.keys() != paths:
        raise ValueError("Incomplete detail source images")
    score, limit = detail.calibration(features)
    out = {}
    for path in sorted(wanted):
        field = score(path)
        if field.max() <= 1.2 * limit:
            raise ValueError("Prior was not a guarded detail warning")
        out[path.parent.name + "/" + path.stem] = list(detail.outlines(field, size))[-1]
    return out


def pack(prior, median, learned, new, truth):
    masks = [prior, median, learned]
    packed = sum(np.uint8(x) << i for i, x in enumerate(masks))
    ok, buf = cv.imencode(".png", packed, [cv.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise ValueError("Unable to save masks")
    return {
        "counts": [count(x, truth) for x in (*masks, new)],
        "png": base64.b64encode(buf).decode("ascii"),
    }


def unpack(record):
    buf = np.frombuffer(base64.b64decode(record["png"], validate=True), dtype="B")
    packed = cv.imdecode(buf, cv.IMREAD_UNCHANGED)
    if (
        packed is None
        or packed.ndim != 2
        or packed.dtype != np.uint8
        or max(packed.shape) > 640
        or packed.max() > 7
    ):
        raise ValueError("Invalid spatial record")
    return tuple((packed & (1 << i)) != 0 for i in range(3))


def recount(record, old, median, learned, score):
    prior, reference, proposal = unpack(record)
    merged = edge.merge(prior, reference, proposal)
    counts = record["counts"]
    if (
        counts[:3] != [old, median, learned]
        or edge.agreement(reference, proposal) != score
    ):
        raise ValueError("Source counts or agreement changed")
    for mask, (t, h, a) in zip(
        (prior, reference, proposal, merged), counts, strict=True
    ):
        if not (
            all(type(v) is int for v in (t, h, a))
            and a == mask.sum()
            and t == old[0]
            and 0 <= h <= min(t, a)
        ):
            raise ValueError("Invalid spatial counts")
    _, hits, area = counts[-1]
    if not 0 <= hits - learned[1] <= min(old[1], area - learned[2]):
        raise ValueError("Invalid retained overlap")
    return [hits, area]


def audit(root, archives, keys):
    masks = recover(root, archives, keys)
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    result = {}
    for seed in SEEDS:
        model = Recess.learn(train, valid, seed)
        calibration = edge.simulations(model, valid, 17)
        rows = {}
        for key, prior in masks.items():
            path = root / "test" / (key + ".png")
            image = read(path)
            truth = (
                load_mask(root, path.parent.name, path, prior.shape)
                if path.parent.name != "good"
                else np.zeros_like(prior)
            )
            median, learned = edge.views(model, image)
            new = edge.predict(model, image, prior, calibration)
            rows[key] = pack(prior, median, learned, new, truth)
        result[str(seed)] = rows
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = json.loads(Path("normal_parts_edge_agreement_results.json").read_text())
    details = json.loads(Path("normal_parts_detail_scale_results.json").read_text())
    result = {}
    for root in args.roots:
        native = details[root.name]["native"]
        keys = {
            k
            for r in records[root.name].values()
            if r
            for k in r["proposals"]
            if k in native["images"] and native["images"][k][0] > 1.2 * native["limit"]
        }
        if keys:
            result[root.name] = audit(root, args.archives, keys)
    print(json.dumps(result, allow_nan=False))
