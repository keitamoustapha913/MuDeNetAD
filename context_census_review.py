"""Use individual region evidence to decide whether available space is appropriate."""

import numpy as np
import torch

from context_surplus import outline, sample


@torch.no_grad()
def ranked(review, im):
    detector = review.detector
    space = detector.space
    free, parts = space.extract(im)
    if not parts:
        return free, []
    x = torch.from_numpy(sample(im, parts, space.radius))
    score = torch.stack([net(x).flatten() for net in detector.models]).mean(0).numpy()
    order = np.argsort(-score)[: detector.count]
    return free, [(float(score[i]), parts[i]) for i in order]


def inspect(review, im):
    space = review.detector.space
    free, candidates = ranked(review, im)
    if not candidates:
        return [], {"space": free}
    masks = {}
    values = []
    for j, (confidence, part) in enumerate(candidates):
        rect, bright = outline(im, space, part)
        values.append([confidence, float(part[1]), float(part[2])])
        masks[str(j)] = rect
        masks[str(j) + "_bright"] = bright
    masks["all"] = np.logical_or.reduce([masks[str(j)] for j in range(len(candidates))])
    masks["all_bright"] = np.logical_or.reduce(
        [masks[str(j) + "_bright"] for j in range(len(candidates))]
    )
    if len(candidates) == 2:
        masks.update(
            extensions(im.shape[:2], [p for _, p in candidates], review.centers)
        )
    masks["space"] = free
    return values, masks


def route(values, cutoff, policy="both"):
    if len(values) < 2 or values[1][0] <= cutoff:
        return "space"
    if policy in {
        "matched_forward",
        "matched_reverse",
        "longest_forward",
        "longest_reverse",
    }:
        return policy
    if policy == "both":
        return "all"
    if policy == "bright":
        return "all_bright"
    if policy == "shorter":
        return str(int(np.argmin([row[1] for row in values])))
    if policy == "skip":
        return None
    raise ValueError(policy)


def extensions(shape, parts, centers):
    from normal_parts.motif_space import extension, match_lengths

    width = float(np.median(centers[:, 1]))
    lengths = [p[1] for p in parts]
    matched = match_lengths(lengths, centers[:, 0], width / 2)
    result = {}
    for mode, targets in [
        ("matched", matched),
        ("longest", np.repeat(centers[:, 0].max(), 2)),
    ]:
        for tag, direction in [("forward", 1), ("reverse", -1)]:
            region = np.zeros(shape, "uint8")
            for part, target in zip(parts, targets, strict=True):
                _, length, _, center, axis, _ = part
                if length + width / 2 < target:
                    extension(region, center, direction * axis, length, target, width)
            result[mode + "_" + tag] = region > 0
    return result


def deficient(estimate, valid, target, view="mean"):
    """Require a low estimate relative to both the lower tail and the typical count."""
    from context_census import decisions, thresholds

    return bool(decisions(estimate, thresholds(valid, target)[1])[view][0])


class Shortage:
    @classmethod
    def learn(cls, train, valid, seeds=(42, 7)):
        from context_census import Census, prepare
        from context_surplus_roles import RoleReview

        obj = cls()
        obj.review = RoleReview.learn(train, valid)
        if obj.review is None:
            return None
        data = prepare(train, space=obj.review.detector.space)
        if data is None:
            return None
        obj.models = [Census.from_data(data, valid, s) for s in seeds]
        return obj

    def propose(self, im):
        from context_census import estimates

        counts = [(estimates(m.model, im), m.healthy, m.target) for m in self.models]
        if not all(deficient(*row, "single") for row in counts):
            return None
        values, masks = inspect(self.review, im)
        key = route(values, self.review.detector.limits["net"], "matched_forward")
        override = key == "space" and all(deficient(*row, "stable") for row in counts)
        return masks[key], override

    def refine(self, im, prior):
        return merge(prior, self.propose(im))


def merge(prior, proposal):
    if proposal is None:
        return prior
    mask, override = proposal
    if not prior.any() or (override and prior.sum() < mask.sum() / 2):
        return mask
    return prior
