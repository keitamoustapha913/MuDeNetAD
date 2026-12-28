"""Discover mobile components from gaps in a learned material response."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_correspond as sets
from .peak_set import Population, outline, support
from .site_center_field import cutoff
from .site_correspond_gate import calibrate
from .site_mass_geometry import weights
from .site_set import sites
from .site_stable_mass import bins


def gaps(image, table):
    values = table[bins(image)]
    levels, counts = np.unique(values, return_counts=True)
    total = (levels * counts)[::-1]
    threshold = levels[-1 - np.searchsorted(np.cumsum(total), 0.99 * total.sum())]
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    mask = cv.morphologyEx(np.uint8(values >= threshold), cv.MORPH_CLOSE, kernel)
    _, _, stats, points = cv.connectedComponentsWithStats(1 - mask)
    area = stats[1:, cv.CC_STAT_AREA]
    order = np.argsort(-area)[1:11]
    return np.column_stack([area[order], points[1:][order]])


def template(images, table):
    groups = [gaps(im, table) for im in images]
    largest = [r[0, 0] for r in groups if len(r)]
    if len(largest) < len(images) / 2:
        return None
    scale = np.median(largest)
    side = 2 * round(np.sqrt(scale)) + 1
    if side < 5 or side > min(images.shape[1:3]):
        return None
    patches = []
    for im, rows in zip(images, groups, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for area, x, y in rows:
            if scale / 2 < area < 1.5 * scale:
                patches.append(cv.getRectSubPix(gray, (side, side), (x, y)))
    if not patches:
        return None
    result = np.uint8(np.median(patches, axis=0))
    return result if result.std() > 0 else None


def scan(im, pattern):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    radius = len(pattern) // 2
    field = cv.matchTemplate(gray, pattern, cv.TM_CCOEFF_NORMED)
    rows = []
    for _ in range(10):
        _, val, _, (x, y) = cv.minMaxLoc(field)
        rows.append((val, x + radius, y + radius))
        cv.circle(field, (x, y), radius, -1, -1)
    return np.array(rows)


def count(rows):
    low, high = np.quantile(rows[:, :, 0], [0.05, 0.95], axis=0)
    ratios = low[:-1] / high[1:].clip(1e-6)
    return int(ratios.argmax() + 1)


def crops(images, rows, pattern):
    return np.stack(
        [
            sets.patches(im, row[:, 1:], len(pattern) // 3)
            for im, row in zip(images, rows, strict=True)
        ]
    )


def fit(x, k, seed, steps=300):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        data = torch.from_numpy(x)
        for _ in range(steps):
            ids = torch.randint(len(data), (16,))
            patch = data[ids].flatten(0, 1).unsqueeze(1)
            scores = model(sets.normalize(sets.views(patch))).reshape(len(ids), -1)
            target = (torch.arange(x.shape[1]) < k).float().expand_as(scores)
            loss = nn.functional.binary_cross_entropy_with_logits(scores, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def rescore(model, x, rows):
    patches = torch.from_numpy(x).flatten(0, 1).unsqueeze(1)
    values = (
        torch.cat([model(sets.normalize(b)) for b in patches.split(256)])
        .numpy()
        .reshape(x.shape[:2])
    )
    r = np.array(rows).copy()
    r[:, :, 0] = values
    return np.take_along_axis(r, np.argsort(-values, axis=1)[:, :, None], axis=1)


@dataclass
class MobileMaterial:
    pattern: np.ndarray
    detector: nn.Module
    population: Population
    boundary: np.ndarray
    raw_limit: float
    encoders: list

    @classmethod
    def learn(cls, train, validation, seed, *, control=False, table=None):
        pattern = template(train, weights(train, seed) if table is None else table)
        if pattern is None:
            return None, {"reason": "no pattern"}
        rows = np.stack([scan(im, pattern) for im in train])
        k = count(rows)
        report = {"side": len(pattern), "count": k}
        if k < 2:
            return None, report
        clean = np.stack([scan(im, pattern) for im in validation])
        raw_limit = cutoff(clean, k)
        inputs = crops(train, rows, pattern)
        detector = fit(inputs, k, seed)
        a = rescore(detector, inputs, rows)
        b = rescore(detector, crops(validation, clean, pattern), clean)
        limit = cutoff(b, k)
        ok = (b[:, :, 0] > limit).sum(1) == k
        radius = len(pattern) // 6
        if radius < 1:
            return None, report
        _, fixed, _ = sites(a[:, :k, 1:], b[:, :k, 1:], radius)
        report.update(
            raw=int(((clean[:, :, 0] > raw_limit).sum(1) == k).sum()),
            learned=int(ok.sum()),
            total=len(ok),
            fixed=fixed,
        )
        if ok.mean() < 0.95 or fixed >= 0.95:
            return None, report
        pop = Population(radius, k, limit, 0.0)
        region = support(train.shape[1:3], a[:, :k, 1:], 2 * radius)
        reference = crops(train, a[:, :k], pattern)
        validation_crops = crops(validation, b[:, :k], pattern)[ok]
        encoders = []
        for shuffle in (False, True) if control else (False,):
            net = sets.fit(reference, seed, shuffle)
            bank, limits, rate = calibrate(net, reference, validation_crops)
            encoders.append((net, bank, limits))
            report["shuffled" if shuffle else "intact"] = rate
        return cls(pattern, detector, pop, region, raw_limit, encoders), report

    def options(self, image):
        raw = scan(image, self.pattern)
        x = crops([image], [raw], self.pattern)
        rows = rescore(self.detector, x, [raw])[0]
        pop = self.population
        active = rows[:, 0] > pop.cutoff
        base = outline(pop, self.boundary, rows, active)
        results = {
            "raw": outline(pop, self.boundary, raw, raw[:, 0] > self.raw_limit),
            "count": base,
        }
        for label, (net, bank, limits) in zip(("matched", "shuffled"), self.encoders):
            results[label] = base
            if int(active.sum()) == pop.count:
                selected = crops([image], [rows[: pop.count]], self.pattern)
                alarms = sets.compare(bank, sets.embed(net, selected))[0] > limits
                if alarms[1]:
                    results[label] = self.boundary
        return results

    def predict(self, image):
        return self.options(image)["matched"]


def envelope(region):
    x, y, w, h = cv.boundingRect(region.astype("B"))
    box = np.zeros_like(region)
    box[y : y + h, x : x + w] = True
    return box


def turn_masks(image, original, detect):
    """Align length predictions from all four orientations to the original."""
    masks = [original]
    for k in range(1, 4):
        rotated = np.ascontiguousarray(np.rot90(image, k))
        masks.append(np.rot90(detect(rotated), -k))
    return vote_masks(masks)


def vote_masks(masks):
    votes = np.sum(masks, axis=0)
    majority = sum(mask.any() for mask in masks) >= 3
    return {
        "union": votes > 0,
        "pixel_vote": votes >= 3,
        "turns": (votes > 0) & majority,
    }


@dataclass
class MobileInventory:
    compact: MobileMaterial
    span: object
    counter: object = None
    space: object = None
    presence: object = None

    @classmethod
    def learn(cls, train, validation, seed, *, control=False, table=None):
        from .site_span_partner import Span

        compact, report = MobileMaterial.learn(
            train, validation, seed, control=control, table=table
        )
        if compact is None:
            return None, report
        return cls(compact, Span.learn(train, validation, seed)), report

    def fit_checks(self, train, validation, seed, *, space=False, presence=False):
        """Learn all requested refinements from healthy examples."""
        from .site_span_count import SpanCount

        if self.span is None:
            return
        self.counter = SpanCount.learn(train, validation, self.span, seed)
        if space or presence:
            from .site_free_space import FreeSpace

            self.space = FreeSpace.learn(train, self.compact, self.span, seed)
        if presence:
            from .site_span_presence import Presence

            self.presence = Presence.learn(validation, self.span, self.counter, seed)

    def options(self, image, *, turns=False, records=None):
        masks = self.compact.options(image)
        if self.span is None:
            return masks
        compact = masks["matched"]
        region = self.compact.boundary
        observations = None
        if self.counter is not None or records is not None:
            from .site_span_count import views

            observations = list(views(image, self.span))
            if records is not None:
                records.extend(record for _, record in observations)
        dense, _, missing, partner = self.span.options(
            image,
            compact,
            region,
            record=None if observations is None else observations[0][1],
        )
        masks["length"] = dense
        masks["missing"] = missing
        masks["partner"] = partner
        broad = np.array_equal(missing, region) or np.array_equal(compact, region)
        masks["envelope"] = envelope(region) if broad else missing
        if turns:
            if broad or compact.any():
                keep = masks["envelope"] if broad else compact
                masks.update(dict.fromkeys(("union", "pixel_vote", "turns"), keep))
            else:
                if observations is None:
                    masks.update(turn_masks(image, dense, self.length_mask))
                else:
                    aligned = [dense]
                    for k, (_, record) in enumerate(observations[1:], 1):
                        view = np.rot90(image, k)
                        aligned.append(np.rot90(self.length_mask(view, record), -k))
                    masks.update(vote_masks(aligned))
        if self.counter is not None:
            extra = (
                None
                if broad or compact.any()
                else self.counter.surplus(image, self.span, observations=observations)
            )
            masks["recount"] = (
                masks.get("turns", masks["envelope"]) if extra is None else extra
            )
        if self.space is not None:
            base = masks.get("recount", masks.get("turns", masks["envelope"]))
            masks["area"], masks["free"] = (
                self.space.predict(image) if broad else (base, base)
            )
        if self.presence is not None:
            masks["presence"] = self.presence.review(
                image, self, broad, masks["free"], observations=observations
            )
        return masks

    def length_mask(self, image, record=None):
        from . import extent_dense

        if record is None:
            record = extent_dense.observe(image, self.span.dense)
        return extent_dense.outline(
            image.shape[:2], record, self.span.limits, self.span.dense[-1]
        )

    def predict(self, image, *, turns=False):
        masks = self.options(image, turns=turns)
        return self.select(masks, turns=turns)

    @staticmethod
    def select(masks, *, turns=False):
        if "presence" in masks:
            return masks["presence"]
        if "free" in masks:
            return masks["free"]
        if "recount" in masks:
            return masks["recount"]
        return masks.get("turns" if turns else "envelope", masks["matched"])
