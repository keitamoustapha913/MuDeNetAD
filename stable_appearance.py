"""Learn appearance assignments by recovering clean cells after additive noise."""

import torch

from moving_groups import Appearance


class StableAppearance(Appearance):
    @classmethod
    def fit(cls, train, seed, steps=600):
        data = torch.as_tensor(train, dtype=torch.float32).reshape(-1, train.shape[-1])
        mean = data.mean(0)
        std = data.std(0, unbiased=False).clamp_min(0.05)
        x = (data - mean) / std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(x.shape[1])
            net.register_buffer("mean", mean)
            net.register_buffer("std", std)
            opt = torch.optim.AdamW(net.parameters(), lr=0.008)
            for _ in range(steps):
                cells = x[torch.randint(len(x), (1024,))]
                noisy = cells + torch.randn_like(cells) * (0.02 / std)
                weights = net.encode(noisy).softmax(-1)
                error = (net.decode(weights) - cells).square().mean()
                entropy = -(weights * weights.clamp_min(1e-8).log()).sum(1).mean()
                loss = error + 0.01 * entropy
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()
