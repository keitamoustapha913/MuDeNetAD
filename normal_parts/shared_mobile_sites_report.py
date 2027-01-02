"""Combine independently learned mobile and spatial inventories with appearance checks."""

import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_field_agreement import agreement, stability
from .shared_field_channels import choose
from .shared_field_channels_cache import NAMES
from .shared_field_regions import resize
from .shared_mobile_sites import (
    Sites,
    chroma,
    discover,
    learn,
    matching_iou,
    objects,
    route,
)
from .shared_outline_cache import key
from .shared_texture_consistency_report import add, summary


def evaluate(root, folder, inventory):
    train = [chroma(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [chroma(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    cut, n, na, nb, active = discover(train, valid)
    yield f"{root.name} color {cut:.1f} {n} {na} {nb} {int(active)}"
    decisions = {}
    for line in (inventory / "selection.txt").read_text().splitlines():
        name, seed, ready, *_ = line.split()
        if name == root.name:
            decisions[int(seed)] = bool(int(ready))
            yield f"inventory {line}"
    sites = {}
    rows = {42: {}, 7: {}}
    same = {seed: {} for seed in rows}
    consistent = active and na == len(train) and nb == len(valid)
    if active:
        rotated = [np.rot90(a).copy() for a in train]
        rotate_valid = [np.rot90(a).copy() for a in valid]
        if discover(rotated, rotate_valid) != (cut, n, na, nb, active):
            raise ValueError("Count changed after rotation")
        for seed in rows:
            models = learn(train, cut, n, seed)
            other = learn(rotated, cut, n, seed)
            for name, a in models.items():
                scores = matching_iou(a, np.rot90(other[name], -1), n)
                yield f"{root.name} net{seed} rotation {name} {scores.mean():.5f} {scores.min():.5f}"
            sites[seed] = {
                name: Sites(train, valid, a, cut) for name, a in models.items()
            }
            for method, site in sites[seed].items():
                yield f"{root.name} net{seed} sites {method} {site.matches[0]} {site.matches[1]} {int(site.active)}"
    with ExitStack() as stack:
        if any(decisions.values()):
            stored = stack.enter_context(np.load(inventory / f"{root.name}.npz"))
        cache = stack.enter_context(np.load(folder / f"{root.name}.npz"))
        expected = [
            (seed, str(path.relative_to(root)))
            for path in sorted(root.glob("test/*/*.png"))
            for seed in rows
        ]
        if list(zip(cache["seeds"], cache["paths"], strict=True)) != expected:
            raise ValueError("Photo order changed")
        for (seed, relative), shape, bits in zip(
            expected, cache["shapes"], cache["masks"], strict=True
        ):
            path = root / relative
            label = path.parent.name
            masks = dict(
                zip(NAMES, np.unpackbits(bits, axis=-1).astype(bool), strict=True)
            )
            field = resize(agreement(masks)["union"], shape)
            free = np.zeros_like(field)
            if decisions[seed]:
                free = (
                    np.unpackbits(
                        stored[key(f"{root.name} {seed}", path)], count=field.size
                    ).reshape(shape)
                    > 0
                )
            outputs = {"union": field, "mobile": free}
            if active:
                x = chroma(read(path))
                count = len(objects((x > cut).astype("B"))[0])
                outputs["count"] = resize(
                    (x > cut) if count > n else np.full(x.shape, count < n), shape
                )
                for name, model in sites[seed].items():
                    outputs[name] = resize(model.predict(x), shape)
            empty = np.zeros_like(field)
            neural = outputs.get("neural", empty)
            outputs["nearest_first"] = choose(
                free, outputs.get("nearest", empty), field
            )
            outputs["field_first"] = choose(field, free, neural)
            outputs["inventory_first"] = choose(free, neural, field)
            outputs["selected"] = route(
                free, neural, field, mobile=decisions[seed], consistent=consistent
            )
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            add(rows[seed], label, truth, outputs)
            if active and label == "logical_anomalies" and count == n:
                add(same[seed], label, truth, outputs)
    previous = Path("shared_field_agreement_results.txt").read_text().splitlines()
    past = Path("shared_texture_consistency_results.txt").read_text().splitlines()
    for seed, group in rows.items():
        lines = list(summary(f"{root.name} net{seed}", group))
        if lines[0] not in previous:
            raise ValueError("Field baseline mismatch")
        if (
            decisions[seed]
            and lines[1].replace(f"net{seed} mobile", f"{seed} added texture")
            not in past
        ):
            raise ValueError("Mobile baseline mismatch")
        yield from lines
        if same[seed]:
            for name, group_rows in same[seed].items():
                hits = sum(int(hit > 0) for _, _, hit, _ in group_rows)
                yield f"{root.name} net{seed} unchanged_count {name} {hits} {len(group_rows)}"
        for name, group_rows in group.items():
            dice = [
                200 * h / (a + p)
                for label, a, h, p in group_rows
                if label == "logical_anomalies"
            ]
            yield f"{root.name} net{seed} logical_detail {name} {np.mean(dice):.3f} {sum(v > 50 for v in dice)} {sum(v > 80 for v in dice)}"
    for line in stability(rows[42], rows[7]):
        yield f"{root.name} {line}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, folder, inventory, *args = sys.argv[1:]
    roots = list(map(Path, args))
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    lines = []
    for root in roots:
        for line in evaluate(root, Path(folder), Path(inventory)):
            print(line, flush=True)
            lines.append(line)
    file = Path("shared_mobile_sites_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
