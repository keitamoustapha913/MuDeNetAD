"""Learn local intrusions against normal texture within discovered materials."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .repeatable import Repeatable
from .shared_insert import Segment, insert


def small(im):
    h, w = im.shape[:2]
    return cv.resize(im, (w // 4 * 2, h // 4 * 2), interpolation=cv.INTER_AREA)


@torch.random.fork_rng(devices=[])
def fit(train, regions, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    points = [np.argwhere(m) for m in regions]
    patches = []
    for im in train:
        a = cv.copyMakeBorder(small(im), 32, 32, 32, 32, cv.BORDER_REFLECT)
        for group in points:
            for y, x in group[rng.integers(len(group), size=3)]:
                patches.append(a[y : y + 64, x : x + 64].copy())
    bank = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float() / 255
    colors = bank[:, :, 32, 32]
    net = Segment()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1500):
        x = bank[torch.randint(len(bank), (16,))]
        edited, target = insert(x, colors)
        pred = net((edited - 0.5) * 3)
        loss = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Patchwork:
    @classmethod
    def learn(cls, train, valid, seed):
        base = Repeatable.learn(train, valid, seed)
        if base is None:
            return None
        obj = cls()
        obj.regions = [
            cv.resize(
                r.mask.astype("B"),
                small(train[0]).shape[1::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
            for r in base.groups["learned"]
        ]
        obj.net = fit(train, obj.regions, seed)
        obj.limits = np.max([obj.rank(im)[1] for im in valid], 0)
        return obj

    @torch.no_grad()
    def rank(self, im):
        x = torch.tensor(small(im)).permute(2, 0, 1).float() / 255
        x = F.pad(x[None], (32, 32, 32, 32), mode="reflect")
        logits = self.net((x - 0.5) * 3)[0, 0, 32:-32, 32:-32].numpy()
        smooth = cv.blur(logits, (5, 5))
        return logits, np.array([smooth[m].max() for m in self.regions])

    def options(self, im):
        logits, peaks = self.rank(im)
        for j, (region, delta) in enumerate(
            zip(self.regions, peaks - self.limits, strict=True)
        ):
            if delta <= 0:
                continue
            local = cv.blur(logits, (5, 5))
            y, x = np.unravel_index(
                np.where(region, local, -np.inf).argmax(), region.shape
            )
            for label, level in [("low", -1.5), ("mid", 0), ("high", 1.5)]:
                n, cc = cv.connectedComponents(np.uint8(logits > level))
                if n < 2 or not cc[y, x]:
                    continue
                piece = cc == cc[y, x]
                mask = (
                    cv.resize(
                        piece.astype("B"),
                        im.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                yield f"{j}_{label}", (float(delta), mask)


def choose(prior, options, method="mid", limit=20000):
    if prior >= limit:
        return None
    return max(
        (k for k in options if k.endswith("_" + method)),
        key=lambda k: options[k][0],
        default=None,
    )


class Local:
    @classmethod
    def learn(cls, train, valid, seed, base=None):
        from .site_material_inserts import fit as fit_local
        from .site_material_inserts import predict

        base = base or Repeatable.learn(train, valid, seed)
        if base is None:
            return None
        obj = cls()
        obj.parts = []
        a, b = [np.stack([small(im) for im in group]) for group in (train, valid)]
        for part in base.groups["learned"]:
            mask = (
                cv.resize(
                    part.mask.astype("B"),
                    a.shape[1:3][::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            model = fit_local(a, mask, seed)
            if model is None:
                continue
            ref = predict(model, a[::4], mask)
            weight = 1 + 20 * cv.GaussianBlur(ref.mean(0), (11, 11), 2)
            limit = max(
                obj.measure(score / weight, mask)[0]
                for score in predict(model, b, mask)
            )
            obj.parts.append((model, mask, weight, limit))
        return obj

    @staticmethod
    def measure(score, mask):
        from .site_material_inserts import components

        inside = cv.erode(mask.astype("B"), np.ones((9, 9), "B")) > 0
        strength, labels = components(score, inside)
        if not len(strength):
            return 0, None
        return float(strength.max()), labels == 1 + strength.argmax()

    def options(self, im):
        from .site_material_inserts import predict

        data = small(im)[None]
        for j, (model, mask, weight, limit) in enumerate(self.parts):
            score = predict(model, data, mask)[0] / weight
            peak, core = self.measure(score, mask)
            if peak <= limit:
                continue
            for key, level in [("low", 0.12), ("mid", 0.25), ("high", 0.5)]:
                _, cc = cv.connectedComponents(np.uint8(score > level))
                piece = cc == cc[core][0]
                out = (
                    cv.resize(
                        piece.astype("B"),
                        im.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                yield f"{j}_{key}", (peak / max(1, limit), out)


class Palette:
    @classmethod
    def learn(cls, train, valid, seed, base=None):
        from scipy.ndimage import distance_transform_edt

        from .grid_material import bins

        base = base or Repeatable.learn(train, valid, seed)
        if base is None:
            return None
        obj = cls()
        obj.parts = []
        a, b = [np.stack([bins(small(im)) for im in group]) for group in (train, valid)]
        for part in base.groups["learned"]:
            mask = (
                cv.resize(
                    part.mask.astype("B"),
                    a.shape[1:3][::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            counts = np.bincount(a[:, mask].ravel(), minlength=64**3).reshape((64,) * 3)
            d = distance_transform_edt(counts < 5).astype("f").ravel()
            ceiling = max(obj.measure(d[frame], mask)[0] for frame in b)
            obj.parts.append((mask, d, ceiling))
        return obj

    @staticmethod
    def measure(field, mask):
        local = cv.blur(field * mask, (9, 9))
        return float(local[mask].max()), local

    def options(self, im):
        from .grid_material import bins

        idx = bins(small(im))
        for j, (mask, d, ceiling) in enumerate(self.parts):
            peak, local = self.measure(d[idx], mask)
            if peak <= ceiling:
                continue
            for key, level in [("low", 0.1), ("mid", 0.25), ("high", 0.5)]:
                _, cc = cv.connectedComponents(
                    np.uint8(mask & (local > level * ceiling))
                )
                ids = np.unique(cc[mask & (local > ceiling)])
                piece = np.isin(cc, ids[ids > 0])
                out = (
                    cv.resize(
                        piece.astype("B"),
                        im.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                yield f"{j}_{key}", (peak / max(0.001, ceiling), out)


class Shadow:
    """Find material that is both unusually dark and weakly saturated."""

    @staticmethod
    def field(im):
        return cv.cvtColor(small(im), cv.COLOR_BGR2HSV)[:, :, 1:].astype("f")

    @classmethod
    def learn(cls, train, valid, seed):
        from .materials import compartments

        _, parts = compartments(train)
        if len(parts) < 2:
            return None
        obj = cls()
        obj.parts = []
        a, b = [np.stack([cls.field(im) for im in group]) for group in (train, valid)]
        for part in parts:
            mask = (
                cv.resize(
                    part.astype("B"), a.shape[1:3][::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            bounds = np.percentile(a[::4, mask], [10, 25, 40, 50], axis=(0, 1))
            for i, level in enumerate(bounds):
                limit = max(((x[mask] < level).all(-1)).sum() for x in b)
                obj.parts.append((mask, level, limit, i))
        return obj

    def options(self, im):
        field = self.field(im)
        for j, (mask, level, limit, i) in enumerate(self.parts):
            v = mask & (field < level).all(-1)
            if v.sum() <= limit:
                continue
            filled = cv.morphologyEx(
                v.astype("B"), cv.MORPH_CLOSE, np.ones((7, 7), "B")
            )
            out = cv.resize(filled, im.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
            yield f"{j // 4}_{i}", (float(v.sum() / max(limit, 1)), out)


def select(prior, options, use_local=True, use_palette=True, use_shadow=True):
    def strongest(prefix, suffix, limit):
        return max(
            (
                k
                for k, (ratio, _) in options.items()
                if k.startswith(prefix) and k.endswith(suffix) and ratio > limit
            ),
            key=lambda k: options[k][0],
            default=None,
        )

    if use_shadow and prior:
        key = strongest("shadow_", "_1", 2)
        if key and prior > 2 * options[key][1]:
            return key
    if prior >= 16384:
        return None
    local = strongest("local_", "_mid", 1.3) if use_local else None
    palette = strongest("palette_", "_mid", 1.6) if use_palette else None
    if (
        use_local
        and prior
        and len({k.split("_")[1] for k in options if k.startswith("local_")}) > 1
    ):
        return None
    if (
        local
        and options[local][1] >= prior * 0.1
        and (prior < 8192 or options[local][0] > 3)
    ):
        if (
            palette
            and options[palette][1] > 2 * options[local][1]
            and options[palette][0] > 2
        ):
            return palette
        return local
    if palette and (
        not prior or (options[palette][0] > 2 and options[palette][1] < prior)
    ):
        return palette
    return None


class MaterialReview:
    def __init__(self, prior, models):
        self.prior = prior
        self.models = models

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_recolor import RecolorReview

        prior = RecolorReview.learn(train, valid, seed)
        shadow = Shadow.learn(train, valid, seed)
        if shadow is None:
            return cls(prior, {})
        base = Repeatable.learn(train, valid, seed)
        return cls(
            prior,
            {
                "shadow": shadow,
                "local": Local.learn(train, valid, seed, base),
                "palette": Palette.learn(train, valid, seed, base),
            },
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        opts = {
            f"{name}_{key}": item
            for name, model in self.models.items()
            for key, item in model.options(image)
        }
        key = select(prior.sum(), {k: (v, m.sum()) for k, (v, m) in opts.items()})
        return prior if key is None else opts[key][1]
