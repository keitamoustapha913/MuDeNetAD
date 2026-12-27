"""Learn which surface predictions to retain from simulated changes and healthy views."""

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_film import Film, film_scores, fx, fy, mass, overlay, project, views


def round_overlay(c, rng):
    theta = rng.uniform(-np.pi, np.pi)
    u = fx * np.cos(theta) + fy * np.sin(theta) - rng.uniform(-20, 20)
    v = fy * np.cos(theta) - fx * np.sin(theta) - rng.uniform(-20, 20)
    r = rng.uniform(9, 38)
    alpha = np.float32((u / r) ** 2 + (v / rng.uniform(0.5 * r, r)) ** 2 <= 1)
    strength = rng.uniform(0.09, 0.48)
    light = rng.uniform(110, 235)
    out = c + strength * cv.GaussianBlur(alpha, (5, 5), rng.uniform(0.4, 1.3))[
        ..., None
    ] * (light - c.astype("f"))
    return out.clip(0, 255).astype("B"), cv.resize(
        alpha, (48, 48), interpolation=cv.INTER_AREA
    )


def simulated(cubes, nets, seed, draw=overlay):
    rng = np.random.default_rng(seed)
    c, t = zip(*(draw(im, rng) for im in cubes.reshape(-1, 96, 96, 3)))
    return np.stack([film_scores(net, np.stack(c)) for net in nets]), np.stack(t)


def features(row):
    # Sorting lets any of the four networks occupy any position.
    ranked = np.sort(row, axis=0)
    mean = ranked.mean(0)
    extras = [cv.blur(mean, (w, w)) for w in (3, 9, 21)]
    extras.extend(
        [
            np.full_like(mean, mean.clip(0).mean()),
            np.full_like(mean, ranked[0].clip(0).mean()),
        ]
    )
    return np.dstack([*list(ranked / 5), *(z / 5 for z in extras[:3]), *extras[3:]])


def examples(bank, sim, truth):
    x = []
    y = []
    for fields, masks in [(bank, None), (sim, truth)]:
        for i, row in enumerate(fields.transpose(1, 0, 2, 3)):
            z = features(row)
            keep = np.arange(row[0].size).reshape(row[0].shape) % 17 == i % 17
            x.append(z[keep])
            y.append(masks[i][keep] if masks is not None else np.zeros(keep.sum(), "f"))
    return torch.from_numpy(np.vstack(x)), torch.from_numpy(np.concatenate(y))


def fit_net(data, seed):
    x, y = data
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(750):
            j = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[j]).flatten(), y[j]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def combine(fields, net):
    if net is None:
        return fields.mean(0)
    out = []
    for batch in np.array_split(fields, 1 + fields.shape[1] // 16, axis=1):
        x = np.stack([features(row) for row in batch.transpose(1, 0, 2, 3)])
        out.append(net(torch.from_numpy(x))[..., 0].numpy())
    return np.concatenate(out)


def limit(fields, valid, simulated_fields, trusted):
    normal = max(mass(fields)[trusted].max(initial=0), mass(valid).max())
    return float(max(normal, np.percentile(mass(simulated_fields), 10)))


def peak_limit(synthetic, minimum):
    active = synthetic[mass(synthetic) > minimum]
    if not len(active):
        return float("inf")
    return float(np.percentile(active.max(axis=(1, 2)), 5))


@dataclass
class Combiner:
    model: object
    nets: list
    locations: object
    mergers: dict
    thresholds: dict
    peaks: dict = field(default_factory=dict)

    @classmethod
    def learn(cls, train, val):
        source = Film.learn(train, val)
        return (
            None
            if source is None or source.locations is None
            else cls.fit(source, train, val)
        )

    @classmethod
    def fit(cls, source, train, val):
        nets = list(source.nets.values())
        tp, a = views(source.model, train)
        _, b = views(source.model, val)
        bank = np.stack([film_scores(net, a) for net in nets])
        valid = np.stack([film_scores(net, b) for net in nets])
        sim, target = simulated(a, nets, 42)
        sv, _ = simulated(b, nets, 7)
        strips = cls.build(source, tp, bank, valid, sim, target, sv)
        round_fields, masks = simulated(a, nets, 42, round_overlay)
        rounded, _ = simulated(b, nets, 7, round_overlay)
        mixed = cls.build(
            source,
            tp,
            bank,
            valid,
            np.concatenate((sim, round_fields), axis=1),
            np.concatenate((target, masks)),
            np.concatenate((sv, rounded), axis=1),
        )
        return strips.with_mixed(mixed, np.concatenate((sv, rounded), axis=1))

    def with_mixed(self, mixed, synthetic):
        mergers = self.mergers | {"mixed" + k: v for k, v in mixed.mergers.items()}
        thresholds = self.thresholds | {
            "mixed" + k: v for k, v in mixed.thresholds.items()
        }
        peaks = {
            k: peak_limit(combine(synthetic, mergers[k]), thresholds[k])
            for k in ("mixed42", "mixed7")
        }
        return Combiner(
            self.model, self.nets, self.locations, mergers, thresholds, peaks
        )

    @classmethod
    def build(cls, source, tp, bank, valid, sim, target, sv):
        data = examples(bank, sim, target)
        trusted = tp[:, :-1, 2].ravel() >= source.floor
        mergers = {"mean": None, **{str(s): fit_net(data, s) for s in (42, 7)}}
        thresholds = {
            k: limit(combine(bank, n), combine(valid, n), combine(sv, n), trusted)
            for k, n in mergers.items()
        }
        return cls(
            source.model,
            list(source.nets.values()),
            source.locations,
            mergers,
            thresholds,
        )

    def methods(self):
        return [
            *self.mergers,
            *["adaptive" + k[5:] for k in self.peaks],
            *["review" + s for s in ("42", "7") if "mixed" + s in self.mergers],
        ]

    def predict(self, points, fields, shape):
        if self.locations is None:
            return {}
        keep = self.locations.accepts(points[:-1])
        out = {}
        average = fields.mean(0)
        for k, net in self.mergers.items():
            fs = combine(fields, net)
            sel = keep & (mass(fs) > self.thresholds[k])
            if k in ("mixed42", "mixed7"):
                cuts = {"review": np.log(99.0)}
                if k in self.peaks:
                    cuts["adaptive"] = self.peaks[k]
                for label, cut in cuts.items():
                    confident = sel & (fs.max(axis=(1, 2)) > cut)
                    if confident.any():
                        region = np.zeros(shape, bool)
                        for f, p in zip(
                            average[confident], points[:-1][confident], strict=True
                        ):
                            region |= project(f, p, self.model.radius, shape)
                        if region.any():
                            out[label + k[5:]] = region
            if not sel.any():
                continue
            mask = np.zeros(shape, bool)
            for f, p in zip(fs[sel], points[:-1][sel], strict=True):
                mask |= project(f, p, self.model.radius, shape)
            if mask.any():
                out[k] = mask
        return out

    def options(self, im):
        pts, cc = views(self.model, [im])
        return self.predict(
            pts[0], np.stack([film_scores(net, cc) for net in self.nets]), im.shape[:2]
        )

    def refine(self, im, previous):
        mask = self.options(im).get("adaptive42")
        return mask if mask is not None and mask.sum() > previous.sum() else previous
