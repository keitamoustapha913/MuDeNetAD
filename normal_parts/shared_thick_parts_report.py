"""Replay the pair experiment on the same appearance masks as the site study."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_field_agreement import agreement
from .shared_field_channels_cache import NAMES
from .shared_field_regions import resize
from .shared_mobile_sites import chroma
from .shared_texture_consistency_report import add, summary
from .shared_thick_parts import Inspector, discover, learn, measure


def changed(prefix, group, baseline, methods):
    for label in ("logical_anomalies", "structural_anomalies", "good"):
        for method in methods:
            changes = [
                (b[2] > 0, a[2] > 0)
                for a, b in zip(group[baseline], group[method], strict=True)
                if a[0] == label and a != b
            ]
            yield f"{prefix} changed {method} {label} {len(changes)} {changes.count((True, False))} {changes.count((False, True))}"


def evaluate(
    root,
    completion=None,
    body=None,
    local=None,
    link=None,
    contact=None,
    surplus=None,
    study=None,
    *,
    capture=None,
):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    images = [read(path) for path in train + valid]
    xs = list(map(chroma, images))
    n = len(train)
    cut, scores, k = discover(xs[:n], xs[n:])
    yield f"{root.name} cutoff {cut} sizes {scores} selected {k}"
    prior = [
        line
        for line in Path("shared_mobile_sites_results.txt").read_text().splitlines()
        if line.startswith(root.name + " net") and line.split()[2] == "selected"
    ]
    if len(prior) != 2:
        raise ValueError("Missing prior runs")
    if k is None:
        for line in prior:
            yield line.replace(" selected ", " retained ")
        return
    healthy = [measure(im, x, cut, k) for im, x in zip(images, xs, strict=True)]
    models = {}
    rows = {42: {}, 7: {}}
    extra = {}
    texture = {}
    sections = {}
    paths_by_seed = {}
    contacts = {}
    inventories = {}
    studies = {}
    for seed in rows:
        if completion:
            extra[seed] = completion(xs[:n], cut, k, seed)
            for method, total, position, size in extra[seed].validation(xs[n:]):
                yield f"{root.name} net{seed} hidden {method} {total} {position:.3f} {size:.3f}"
        if body:
            texture[seed] = {}
            for method in ("linear_body", "neural_body"):
                detector = body(
                    images, xs, n, extra[seed], seed, method == "linear_body"
                )
                texture[seed][method] = detector
                yield f"{root.name} net{seed} recovered {method} {detector.counts} {int(detector.active)} {getattr(detector, 'minimum', 0):.5f}"
        if local:
            section = local(images, xs, n, texture[seed]["neural_body"], seed)
            sections[seed] = section
            yield f"{root.name} net{seed} spacing {section.step} {getattr(section, 'matches', None)} {getattr(section, 'border', None)}"
            for name, limit in section.limits.items():
                yield f"{root.name} net{seed} limit {name} {limit:.5f} validation_mae {section.errors[name]:.5f}"
        if link:
            links = link(images, healthy, n, cut, seed)
            paths_by_seed[seed] = links
            for method, check in links.checks.items():
                yield f"{root.name} net{seed} calibration {method} {links.width:.4f} {links.gap} {check.minimum:.5f} {check.limit:.5f}"
        if contact:
            sites = contact(xs, healthy, n, cut, sections[seed].step, seed)
            contacts[seed] = sites
            for name, matches in sites.matches.items():
                yield f"{root.name} net{seed} contacts {name} {matches} {int(sites.active[name])}"
        if surplus:
            inventory = surplus(
                images, xs, n, texture[seed]["neural_body"], paths_by_seed[seed], seed
            )
            inventories[seed] = inventory
            for name, (hits, total) in inventory.controls.items():
                yield f"{root.name} net{seed} synthetic {name} {inventory.k} {inventory.limit:.7f} {hits} {total}"
        studies[seed] = []
        for factory in study if isinstance(study, tuple) else (study,) if study else ():
            experiment = factory(images, xs, n, inventories[seed], sections[seed], seed)
            if not experiment.methods:
                break
            studies[seed].append(experiment)
            for line in experiment.details:
                yield f"{root.name} net{seed} {line}"
        models[seed] = {"geometry": Inspector(healthy)}
        for name in ("shuffled", "learned"):
            pred = learn(healthy[:n], seed, name == "shuffled")
            error = np.mean([abs(pred(p) - p.widths.mean()) for p in healthy[n:]])
            yield f"{root.name} net{seed} validation_mae {name} {error:.4f}"
            models[seed][name] = Inspector(healthy, pred)
    with np.load(Path(".artifacts/channel_masks") / f"{root.name}.npz") as cache:
        paths = sorted(root.glob("test/*/*.png"))
        expected = [
            (seed, str(path.relative_to(root))) for path in paths for seed in rows
        ]
        if list(zip(cache["seeds"], cache["paths"], strict=True)) != expected:
            raise ValueError("Cache mismatch")
        masks = cache["masks"]
        shapes = cache["shapes"]
        for i, path in enumerate(paths):
            im = read(path)
            x = chroma(im)
            p = measure(im, x, cut, k)
            label = path.parent.name
            shape = im.shape[:2]
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            for j, seed in enumerate(rows):
                index = i * len(rows) + j
                if tuple(shapes[index]) != shape:
                    raise ValueError("Resolution mismatch")
                channels = dict(
                    zip(
                        NAMES,
                        np.unpackbits(masks[index], axis=-1).astype(bool),
                        strict=True,
                    )
                )
                field = resize(agreement(channels)["union"], shape)
                outputs = {"selected": field}
                for name, model in models[seed].items():
                    mask = model.mask(p, x.shape)
                    outputs[name] = resize(mask, shape) if mask.any() else field
                if completion:
                    count = p if isinstance(p, int) else 2
                    variants = extra[seed].extend(x, count, None)
                    for method, proposal in variants.items():
                        outputs[method] = (
                            outputs["learned"]
                            if proposal is None
                            else resize(proposal, shape)
                        )
                if body:
                    for method, detector in texture[seed].items():
                        damage, missing = detector.locate(im, x, count)
                        previous = outputs["exposed"]
                        damaged = (
                            resize(damage, shape) if damage is not None else previous
                        )
                        outputs[method + "_damage"] = damaged
                        outputs[method] = (
                            resize(missing, shape) if missing is not None else damaged
                        )
                if local:
                    for method, proposal in sections[seed].locate(im, x).items():
                        outputs[method] = (
                            resize(proposal, shape)
                            if proposal is not None and proposal.any()
                            else outputs["neural_body"]
                        )
                if link:
                    prior_map = outputs.get("average_row", outputs["neural_body"])
                    for name, proposal in paths_by_seed[seed].locate(im, p).items():
                        outputs[name] = (
                            resize(proposal, shape)
                            if proposal is not None
                            else prior_map
                        )
                if contact:
                    for name, proposal in contacts[seed].locate(x, p).items():
                        outputs[name] = (
                            resize(proposal, shape)
                            if proposal is not None
                            else outputs["continuous"]
                        )
                if surplus:
                    for name, proposal in inventories[seed].locate(im, x).items():
                        outputs[name] = (
                            resize(proposal, shape)
                            if proposal is not None
                            else outputs.get("learned_site", outputs["continuous"])
                        )
                    if "neural_pair" in outputs:
                        earlier = outputs.get("learned_site", outputs["continuous"])
                        outputs.update(
                            inventories[seed].combine(earlier, outputs["neural_pair"])
                        )
                for experiment in studies[seed]:
                    prior_mask = outputs[experiment.baseline]
                    for name, proposal in experiment.locate(im, x, prior_mask).items():
                        outputs[name] = (
                            resize(proposal, shape)
                            if proposal is not None
                            else prior_mask
                        )
                if capture is not None:
                    capture(seed, path, outputs)
                add(rows[seed], label, truth, outputs)
    for seed, group in rows.items():
        prefix = f"{root.name} net{seed}"
        lines = list(summary(prefix, group))
        if lines[0] not in prior:
            raise ValueError("Prior selection differs from appearance cache")
        if completion:
            archived = Path("shared_thick_parts_results.txt").read_text().splitlines()
            if lines[3] not in archived:
                raise ValueError("Pair baseline drift")
        if body:
            previous = Path("shared_hidden_end_results.txt").read_text().splitlines()
            if (
                next(line for line in lines if line.startswith(prefix + " exposed "))
                not in previous
            ):
                raise ValueError("Completion baseline drift")
            yield from changed(prefix, group, "exposed", ("linear_body", "neural_body"))
        if local:
            previous = Path("shared_texture_body_results.txt").read_text().splitlines()
            if (
                next(
                    line for line in lines if line.startswith(prefix + " neural_body ")
                )
                not in previous
            ):
                raise ValueError("Body baseline drift")
            yield from changed(prefix, group, "neural_body", sections[seed].limits)
        if link:
            previous = Path("shared_part_rows_results.txt").read_text().splitlines()
            baseline = "average_row" if "average_row" in group else "neural_body"
            if (
                next(line for line in lines if line.startswith(f"{prefix} {baseline} "))
                not in previous
            ):
                raise ValueError("Section baseline drift")
            yield from changed(
                prefix,
                group,
                baseline,
                ["gaps", *paths_by_seed[seed].checks, "continuous"],
            )
        if contact:
            previous = Path("shared_link_trace_results.txt").read_text().splitlines()
            if (
                next(line for line in lines if line.startswith(f"{prefix} continuous "))
                not in previous
            ):
                raise ValueError("Link baseline drift")
            yield from changed(prefix, group, "continuous", contacts[seed].models)
        if surplus:
            previous = Path("shared_contacts_results.txt").read_text().splitlines()
            baseline = "learned_site" if "learned_site" in group else "continuous"
            if (
                next(line for line in lines if line.startswith(f"{prefix} {baseline} "))
                not in previous
            ):
                raise ValueError("Contact baseline drift")
            names = list(inventories[seed].methods)
            if "neural_pair" in names:
                names.extend(["fill_empty", "margin"])
            yield from changed(prefix, group, baseline, names)
        for experiment in studies[seed]:
            previous = Path(experiment.archive).read_text().splitlines()
            if (
                next(
                    line
                    for line in lines
                    if line.startswith(f"{prefix} {experiment.baseline} ")
                )
                not in previous
            ):
                raise ValueError("Study baseline drift")
            yield from changed(prefix, group, experiment.baseline, experiment.methods)
        yield from lines
        for method, records in group.items():
            avg = np.mean(
                [
                    200 * h / (a + b)
                    for label, a, h, b in records
                    if label == "logical_anomalies"
                ]
            )
            yield f"{prefix} mean_logical {method} {avg:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(root):
            print(line, flush=True)
