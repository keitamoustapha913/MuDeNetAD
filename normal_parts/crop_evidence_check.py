"""Compare vacancy decisions on the same real single-deficit candidates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .crop_evidence import CropEvidence, CropVacancy, examples, registered_sample
from .data import load_normals, read
from .role_camera_check import translate
from .role_vacancy import RoleVacancy
from .role_vacancy_check import GROUPS, detect, evaluate, metrics
from .vacancy import Vacancy


def measure(root, model, rows, shift, images, networks, spatial=None):
    report = evaluate(root, model, rows, shift)
    suffix = "_shift" if shift else ""
    for name, evidence in networks.items():
        CropVacancy.calibrate(model, evidence, images, rows["val" + suffix])
        report["limits"][name] = evidence.limit
    if spatial is not None:
        from .center_evidence import CenterVacancy

        policy = CenterVacancy.calibrate(model, spatial, images, rows["val" + suffix])
        report["limits"].update(policy.limits)
    for group in GROUPS:
        paths = sorted((root / "test" / group).glob("*.png"))
        candidates = report["groups"][group]["candidates"]
        for path, row, delta in zip(
            paths, rows[group + suffix], rows[group + "_delta"], strict=True
        ):
            if path.stem not in candidates:
                continue
            image = read(path)
            if shift:
                image = translate(image, delta)
            center, role = model.registered(image, row)
            sample = registered_sample(model, image, center)
            item = candidates[path.stem]
            if spatial is not None:
                for name, value in spatial.scores(sample, role).items():
                    item[name] = [*item["registered"][:2], value]
            for name, evidence in networks.items():
                item[name] = [
                    *item["registered"][:2],
                    float(evidence.score(sample[None])[0]),
                ]
    return report


def check(root, seed, rows=None, *, fraction=0.1, draw=None, centers=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed, fraction=fraction, draw=draw)
    radius = float(rows["radius"])
    vacancy = Vacancy.learn(train, validation, rows["train"], rows["val"], radius, seed)
    if vacancy is None:
        return {"usable": False}
    model = RoleVacancy.learn(
        vacancy, train, rows["train"], validation, rows["val"], radius, seed
    )
    samples = examples(vacancy, train, rows["train"])
    nets = {
        name: CropEvidence.fit(samples, vacancy.masks, seed, visibility=use)
        for name, use in (("visible", True), ("blind", False))
    }
    if nets["visible"] is None:
        raise ValueError("No common footprint")
    spatial = None
    if centers:
        from .center_evidence import CenterEvidence, center_targets

        spatial = CenterEvidence.fit(
            samples, center_targets(vacancy, rows["train"]), len(vacancy.masks), seed
        )
    result = {
        "usable": True,
        "samples": len(samples),
        "original": measure(root, model, rows, False, validation, nets, spatial),
    }
    moved = [
        translate(im, d) for im, d in zip(validation, rows["val_delta"], strict=True)
    ]
    adapted = RoleVacancy.calibrate(
        vacancy,
        model.policy.visual,
        model.policy.coordinates,
        rows["train"][:, :-1, :2],
        moved,
        rows["val_shift"],
        model.radius,
        model.frame,
    )
    result["shifted"] = measure(root, adapted, rows, True, moved, nets, spatial)
    return result


def summarize(records, condition, group, fallback=None):
    rows = []
    for record in records:
        if not record["usable"]:
            continue
        report = record[condition]
        for item in report["groups"][group]["candidates"].values():
            h = p = 0
            for key in (report["method"], fallback):
                if key and item[key][2] < report["limits"][key]:
                    h, p = item[key][:2]
                    break
            rows.append((h, p, item["foreground"]))
    return metrics(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--draw", type=int)
    parser.add_argument("--centers", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: {
                    str(s): check(
                        r,
                        s,
                        fraction=args.fraction,
                        draw=args.draw,
                        centers=args.centers,
                    )
                    for s in (42, 7)
                }
                for r in args.roots
            },
            allow_nan=False,
        )
    )
