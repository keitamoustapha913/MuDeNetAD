"""Screen missing regions, then refit multi-vacancy predictions for eligible views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask
from material_absence import MaterialAbsence, RemnantReview
from normal_parts import live_layout
from normal_parts import multi_vacancy as multi
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from normal_parts.role_vacancy_check import GROUPS


def vacancy_check(root, seed):
    detector, rows = live_layout.prepare(root, seed)
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    vacancy = multi.Vacancy.learn(
        train, valid, rows["train"], rows["val"], rows["radius"], seed
    )
    if vacancy is None:
        raise ValueError("No matching vacancy model")
    memory = multi.LayoutMemory.learn(rows["train"][:, :-1, :2])
    held = rows["val"][:, :-1, :2]
    shapes = multi.geometry(
        memory, held, multi.foreground(train, vacancy), train.shape[1:3]
    )
    limits = multi.calibrate(vacancy, memory, valid, held)
    net = multi.fit(memory, seed)

    def predict(image):
        points, scores = detector.locate(image)
        visible = points[scores >= vacancy.threshold]
        if len(memory.centers) - len(visible) < 2:
            raise ValueError("Candidate is not a multi-vacancy case")
        return multi.propose(vacancy, memory, net, shapes, limits, image, visible)[-1]

    return predict


def screen(root, areas, refit=False, reviewer=MaterialAbsence):
    paths = {
        group + "/" + p.stem: p
        for group in GROUPS
        for p in sorted((root / "test" / group).glob("*.png"))
    }
    if any(paths.keys() != records.keys() for records in areas.values()):
        raise ValueError("Incomplete photograph set")
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    models = {s: reviewer.fit(train, valid, int(s)) for s in areas}
    del train, valid
    checks = {}
    result = {s: {} for s in areas}
    for key, path in paths.items():
        im = read(path)
        for seed, model in models.items():
            previous = areas[seed][key]
            if not previous or not any(
                mask.sum() > previous for mask in model.proposals(im)
            ):
                continue
            if not refit:
                result[seed][key] = previous
                continue
            if seed not in checks:
                checks[seed] = vacancy_check(root, int(seed))
            prior = checks[seed](im)
            if int(prior.sum()) != previous:
                raise ValueError("Refitted vacancy area differs from baseline")
            updated = model.predict(im, prior)
            truth = load_mask(root, path.parent.name, path, prior.shape)
            result[seed][key] = [count(m, truth) for m in (prior, updated)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remnants", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    reviewer = RemnantReview if args.remnants else MaterialAbsence
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = json.loads(Path("material_boundary_areas.json").read_text())
    for root in args.roots:
        areas = {s: products[root.name] for s, products in records.items()}
        print(
            root.name, json.dumps(screen(root, areas, args.refit, reviewer)), flush=True
        )
