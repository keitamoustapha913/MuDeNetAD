"""Choose window and feature jointly from relative motion in normal images."""

from dataclasses import dataclass

import numpy as np

from relative_pose import positions, responses


def candidates(ref):
    # Search a range of image fractions. Every window must support the
    # movements used to create healthy training pairs.
    return sorted(
        {max(25, round(len(ref) * fraction / 100)) for fraction in (5, 10, 15, 20, 25)}
    )


@dataclass
class Axis:
    reference: np.ndarray
    radius: int
    channel: int
    origin: int

    @classmethod
    def fit(cls, ref, pairs, delta):
        best = None
        for radius in candidates(ref):
            scores = np.stack(
                [[responses(p, ref, radius) for p in pair] for pair in pairs]
            )
            estimates = positions(scores.transpose(0, 1, 3, 2))
            error = abs(estimates[:, 1] - estimates[:, 0] - delta[:, None])
            origins = np.rint(np.median(estimates[:, 0], axis=0)).astype(int)
            scatter = abs(estimates[:, 0] - origins).mean(0)
            for k, loss in enumerate(error.mean(0)):
                cost = (loss, scatter[k], radius, k)
                if best is None or cost < best[0]:
                    best = cost, cls(ref, radius, k, int(origins[k]))
        return best[1]

    def predict(self, profile):
        k = self.channel
        scores = responses(
            profile[:, k : k + 1], self.reference[:, k : k + 1], self.radius
        )
        return int(positions(scores[:, 0])) - self.origin


@dataclass
class Pose:
    axes: tuple

    @classmethod
    def fit(cls, reference, pairs, delta):
        return cls(
            tuple(
                Axis.fit(ref, [[p[ax] for p in pair] for pair in pairs], delta[:, ax])
                for ax, ref in enumerate(reference)
            )
        )

    def estimate(self, image):
        from relative_pose import projection

        return self.from_profiles(projection(image))

    def from_profiles(self, profiles):
        return np.array(
            [axis.predict(q) for axis, q in zip(self.axes, profiles, strict=True)]
        )
