"""Estimate local counts from synthetic sums of normal component measurements."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .frame_offset import FrameOffset
from .registered_structure import predict
from .role_mass import RoleMass
from .stationary import Stationary


def fit_counts(ratios, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        single = torch.as_tensor(ratios, dtype=torch.float32).flatten()
        double = single + single[torch.randperm(len(single))]
        x = torch.cat((torch.zeros_like(single), single, double))[:, None]
        y = torch.arange(3).repeat_interleave(len(single))
        net = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 3))
        opt = torch.optim.Adam(net.parameters(), lr=0.04)
        for _ in range(150):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x), y).backward()
            opt.step()
        return net.eval()


def classify(net, ratios):
    with torch.no_grad():
        return (
            net(torch.as_tensor(ratios, dtype=torch.float32)[:, None]).argmax(1).numpy()
        )


class MassCount:
    @classmethod
    def learn(cls, train, val, rows, radius, seed, *, table=None):
        self = cls()
        frame = FrameOffset.learn(train)
        self.mass = RoleMass.fit(
            SimpleNamespace(frame=frame), train, rows, radius, seed, table=table
        )
        self.limits = self.mass.calibrate(val)
        limit = self.limits["learned"]
        if not limit or limit["limit"] is None:
            return None
        role = self.mass.assignments["learned"]

        def ratios(images):
            return np.concatenate(
                [role.observe(*self.mass.features(im))[1] for im in images]
            )

        self.net = fit_counts(ratios(train), seed)
        self.errors = int((classify(self.net, ratios(val)) != 1).sum())
        self.structure = Stationary.learn(train, val, seed)
        return self

    def proposals(self, image):
        offset, field = self.mass.features(image)
        labels, ratios = self.mass.assignments["learned"].observe(offset, field)
        limit = self.limits["learned"]
        masks = {}
        for name, counts in [
            ("neural", classify(self.net, ratios)),
            (
                "threshold",
                np.select(
                    [ratios < limit["low"] / 2, ratios > limit["limit"]], [0, 2], 1
                ),
            ),
        ]:
            extra = np.r_[False, counts == 2][labels] & (field > 0)
            for region, mask in self.mass.footprints(
                image, np.flatnonzero(counts == 0), extra
            ).items():
                if mask.any():
                    masks[name + "_" + region] = mask
        if self.structure is not None:
            mask = predict(self.structure, self.mass.frame, image)
            if mask is not None:
                masks["divider"] = mask
        return masks

    def predict(self, image):
        masks = self.proposals(image)
        return masks.get(
            "neural_repeat", masks.get("divider", np.zeros(image.shape[:2], bool))
        )
