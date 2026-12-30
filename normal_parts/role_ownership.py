"""Transfer pixel ownership to one missing landmark without changing alarm gates."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from .data import load_normals, read
from .landmark_targets import correspondence
from .logical_scan_check import count
from .role_sharpness import experiment
from .role_vacancy_check import GROUPS
from .shared_completion import LayoutMemory
from .shared_completion_check import locate
from .shared_completion_results import measure
from .soft_layout import OccupancyNet, examples
from .vacancy import Vacancy

METHODS = ("calibrated", "nearest", "transferred")


def spacing(centers):
    scale = np.median(np.sort(cdist(centers, centers), axis=1)[:, 1])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Need distinct spatial roles")
    return float(scale)


@torch.random.fork_rng(devices=[])
def fit(sources, seed, steps=600):
    """Learn a common score for offsets from competing roles."""
    torch.manual_seed(seed)
    sets = []
    for points in sources:
        ordered = torch.tensor(correspondence(points), dtype=torch.float32)
        centers = ordered.mean(0)
        scale = spacing(centers)
        offsets = (ordered - centers) / scale
        sets.append((offsets, centers, scale, offsets.std(0).median(0).values))
    net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for step in range(steps):
        offsets, centers, scale, spread = sets[step % len(sets)]
        n, k, _ = offsets.shape
        roles = torch.randint(k, (128,))
        # Perturb a detected center by the typical within-role variation.
        query = offsets[torch.randint(n, (128,)), roles] + torch.randn(128, 2) * spread
        delta = query[:, None] + (centers[roles, None] - centers) / scale
        loss = nn.functional.cross_entropy(net(delta).squeeze(-1), roles)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def outlines(mask, role, centers, net):
    """Restrict the original prediction to pixels owned by the absent role."""
    y, x = np.where(mask)
    if not len(x):
        return mask, mask.copy(), mask.copy()
    sites = torch.as_tensor(centers, dtype=torch.float32)
    scale = spacing(sites)
    pixels = torch.tensor(np.column_stack([x, y]), dtype=torch.float32)
    nearest, learned = mask.copy(), mask.copy()
    for start in range(0, len(x), 8192):
        chunk = slice(start, start + 8192)
        delta = (pixels[chunk, None] - sites) / scale
        nearest[y[chunk], x[chunk]] = (delta.square().sum(-1).argmin(1) == role).numpy()
        learned[y[chunk], x[chunk]] = (net(delta).squeeze(-1).argmax(1) == role).numpy()
    return mask, nearest, learned


def evaluate(
    root,
    rows,
    validation,
    vacancy,
    memory,
    predict,
    net,
    additions=None,
    context=None,
    endpoint=False,
    texture=None,
):
    methods = METHODS
    if additions is not None:
        from .role_motion import POLICIES, expand

        methods = POLICIES

    if context is not None:
        from .role_context import proposals

        if additions is None:
            raise ValueError("Context requires motion controls")
        methods = (*methods, "mean_field", "context_field")

    if endpoint is not False:
        from . import role_endpoint

        if context is None:
            raise ValueError("Endpoint requires context")
        methods = (*methods, *role_endpoint.METHODS)

    if texture is not None:
        from . import role_texture

        if endpoint is False:
            raise ValueError("Texture needs endpoint controls")
        methods = (*methods, *role_texture.METHODS)

    def observe(im, c):
        role = np.linalg.norm(memory.centers - c, axis=1).argmin()
        _, mask, values = vacancy.sample_at(im, c, role)
        return float(np.quantile(values, 0.95)), mask, role

    guesses = predict(rows["val"][:, :-2, :2])
    limit = min(observe(im, c)[0] for im, c in zip(validation, guesses, strict=True))
    images = {}
    for group in GROUPS:
        paths = sorted((root / "test" / group).glob("*.png"))
        for path, row, c in zip(
            paths, rows[group], predict(rows[group][:, :-2, :2]), strict=True
        ):
            if (row[:, 2] >= vacancy.threshold).sum() != len(memory.centers) - 1:
                continue
            im = read(path)
            score, local, role = observe(im, c)
            mask = vacancy.project(im.shape[:2], c, local)
            options = outlines(mask, role, memory.centers, net)
            if additions is not None:
                options = expand(options, additions[role])
            if context is not None:
                options = (
                    *options,
                    *proposals(vacancy, context, im, row[:-2, :2], role, c, options[3]),
                )
            if endpoint is not False:
                scorer = endpoint if context[role][2] > 0.5 else None
                offsets = role_endpoint.offsets(
                    scorer, im, c, row[:-2, :2], options[-1]
                )
                original = options[-1]
                options = (
                    *options,
                    *(role_endpoint.move(original, d) for d in offsets),
                )
                if texture is not None:
                    options = (
                        *options,
                        *role_texture.proposals(
                            vacancy,
                            texture,
                            im,
                            row[:-2, :2],
                            role,
                            c + np.rint(offsets[1]),
                            options[-1],
                        ),
                    )
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            counts = {
                name: [*count(proposal, truth)[1:], score]
                for name, proposal in zip(methods, options, strict=True)
            }
            images[group + "/" + path.stem] = [int(truth.sum()), counts]
    result = {"limits": dict.fromkeys(methods, limit), "images": images}
    if context is not None:
        result["explained"] = [model[2] for model in context]
    return result


def run(
    roots,
    seed,
    cache=None,
    *,
    motion=False,
    context=False,
    endpoint=False,
    texture=False,
):
    endpoint = endpoint or texture
    context = context or endpoint
    if len(roots) < 2 or len({p.name for p in roots}) != len(roots):
        raise ValueError("Need distinct products")
    rows = [locate(root, seed) for root in roots] if cache is None else cache
    points = [d["train"][:, :-1, :2] for d in rows]
    sets = [examples(p) for p in points]
    results = {}
    for i, (root, d) in enumerate(zip(roots, rows, strict=True)):
        val = load_normals(root / "validation/good")
        train = load_normals(root / "train/good")
        vacancy = Vacancy.learn(
            train,
            val,
            d["train"],
            d["val"],
            float(d["radius"]),
            seed,
        )
        if vacancy is None:
            results[root.name] = None
            continue
        memory = LayoutMemory.learn(points[i])
        held = sets[:i] + sets[i + 1 :]
        pred, _ = experiment(
            held, seed, OccupancyNet.fit(held, seed), memory, d["val"][:, :-1, :2]
        )
        net = fit(points[:i] + points[i + 1 :], seed)
        additions = None
        models = None
        if motion or context:
            from .role_motion import foreground, prepare

            fields = foreground(train, vacancy)
            additions = prepare(train, d, vacancy, net, seed, fields)
            if context:
                from .role_context import learn

                models = learn(vacancy, d, fields, val, seed)
        scorer = False
        if endpoint:
            from .role_endpoint import learn as learn_endpoint

            scorer = learn_endpoint(train, val, d["val"][:, :-1, :2], models, seed)
        textures = None
        if texture:
            from .role_texture import learn as learn_texture

            textures = learn_texture(train, d, vacancy, fields, models, seed)
        result = evaluate(
            root,
            d,
            val,
            vacancy,
            memory,
            lambda x, p=pred: p(x)["calibrated"],
            net,
            additions,
            models,
            scorer,
            textures,
        )
        results[root.name] = result
    return results


def summary(records):
    return {
        name: None if row is None else {m: measure(row, m) for m in row["limits"]}
        for name, row in records.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--endpoint", action="store_true")
    parser.add_argument("--texture", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(
                args.roots,
                args.seed,
                motion=args.motion,
                context=args.context,
                endpoint=args.endpoint,
                texture=args.texture,
            ),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
