"""Find the repeated site where a narrow path meets each wider part."""

import numpy as np
import torch
from torch import nn


def observations(x, p, cut, step):
    if isinstance(p, int) or p.span < 5 * step:
        return None
    counts = np.rint(p.widths / step).astype(int)
    if counts[0] != counts[1] or counts[0] < 2:
        return None
    n = counts[0]
    t = p.along[x > cut * 0.65]
    q = p.across[x > cut * 0.65]
    out = []
    for sign in (-1, 1):
        d = p.span / 2 - sign * t
        contact = q[(d > step * 1.1) & (d < step * 2.1)]
        if len(contact) < step:
            return None
        pos = np.percentile(contact, [10, 50, 90]) / step + (n - 1) / 2
        if pos[-1] - pos[0] > 1:
            return None
        out.append(pos)
    return np.array(out), n


def nearest(obs):
    pos, n = obs
    return np.rint(pos[:, 1]).astype(int).clip(0, n - 1)


def inputs(obs):
    pos, n = obs
    return np.column_stack((pos, np.full(2, n)))


@torch.random.fork_rng(devices=[])
def learn(train, seed, shuffle=False):
    torch.manual_seed(seed)
    x = torch.tensor(np.vstack([inputs(o) for o in train]), dtype=torch.float32)
    y = torch.tensor(
        np.concatenate([nearest(o)[::-1] for o in train]), dtype=torch.long
    )
    net = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, int(x[:, -1].max())))
    if shuffle:
        for n in x[:, -1].unique():
            ids = torch.where(x[:, -1] == n)[0]
            y[ids] = y[ids[torch.randperm(len(ids))]]
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(600):
        loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(obs):
        logits = net(torch.tensor(inputs(obs), dtype=torch.float32))
        return logits[:, : obs[1]].argmax(1).numpy()[::-1]

    return predict


def region(p, obs, step):
    slots = nearest(obs)
    middle = (obs[1] - 1) / 2
    lo, hi = (np.sort(slots) - middle) * step
    inside = abs(p.along) < (p.span - p.depth) / 2
    return inside & (p.across >= lo - 0.75 * step) & (p.across <= hi + 0.75 * step)


class Contacts:
    def __init__(self, xs, healthy, n, cut, step, seed):
        self.step = step
        self.cut = cut
        self.models = {}
        self.matches = {}
        self.active = {}
        if step is None:
            return
        data = [observations(x, p, cut, step) for x, p in zip(xs, healthy, strict=True)]
        train = [o for o in data[:n] if o is not None]
        valid = [o for o in data[n:] if o is not None]
        if len(train) < n * 0.8 or len(valid) < (len(data) - n) * 0.8:
            return
        self.counts = {o[1] for o in train}
        self.models = {
            "same_site": lambda o: nearest(o)[::-1],
            "shuffled_site": learn(train, seed, True),
            "learned_site": learn(train, seed),
        }
        for name, predict in self.models.items():
            matches = [
                sum(np.array_equal(predict(o), nearest(o)) for o in group)
                for group in (train, valid)
            ]
            self.matches[name] = matches[0], len(train), matches[1], len(valid)
            self.active[name] = matches[0] >= 0.95 * len(train) and matches[
                1
            ] >= 0.95 * len(valid)

    def locate(self, x, p):
        result = dict.fromkeys(self.models)
        if not result:
            return result
        obs = observations(x, p, self.cut, self.step)
        if obs is None or obs[1] not in self.counts:
            return result
        observed = nearest(obs)
        for name, predict in self.models.items():
            if self.active[name] and np.all(predict(obs) != observed):
                result[name] = region(p, obs, self.step)
        return result
