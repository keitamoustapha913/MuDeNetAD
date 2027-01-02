"""Learn which other sites have interchangeable appearances on healthy photos."""

import torch
from torch import nn


def describe(x):
    # Include surroundings to distinguish similar patches in different contexts.
    side = int(x.shape[2] ** 0.5)
    context = nn.functional.avg_pool2d(
        x.unflatten(2, (side, side)), 3, 1, 1, count_include_pad=False
    )
    return torch.cat((x, context.flatten(2)), 1).transpose(1, 2).contiguous()


def alternatives(distance, k=4):
    n = len(distance)
    other = distance.masked_fill(torch.eye(n, dtype=torch.bool), float("inf"))
    return torch.cat(
        [torch.arange(n)[:, None], other.topk(k, largest=False).indices], 1
    )


def routes(train, seed):
    # Learn which sites are mutually confusable when the address is hidden.
    n = train.shape[1]
    side = int(n**0.5)
    ids = torch.arange(n)
    xy = torch.stack([ids // side, ids % side], 1).float()
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(train.shape[2], 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, n),
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.006)
        for _ in range(250):
            site = torch.randint(n, (512,))
            photo = torch.randint(len(train), (512,))
            loss = nn.functional.cross_entropy(net(train[photo, site]), site)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            profile = sum(net(x).softmax(-1).sum(0) for x in train.split(16)) / len(
                train
            )
        random = torch.rand(n, n)
    return net, {
        "fixed": ids[:, None],
        "near": alternatives(
            torch.cdist(xy, xy, compute_mode="donot_use_mm_for_euclid_dist")
        ),
        "random": alternatives(random),
        "mean": alternatives(torch.cdist(train.mean(0), train.mean(0))),
        "learned": alternatives(torch.cdist(profile.sqrt(), profile.sqrt())),
    }


def match(bank, query, sites):
    # Compare independently within each target location, preserving the matched source.
    errors = []
    origins = []
    for group in sites.split(32):
        ref = bank[:, group].permute(1, 2, 0, 3).flatten(1, 2)
        q = query[:, group[:, 0]].transpose(0, 1)
        cost = torch.cdist(q, ref, compute_mode="use_mm_for_euclid_dist")
        idx = cost.argmin(-1)
        row = torch.arange(len(group))[:, None]
        errors.append(q - ref[row, idx])
        origins.append(group[row, idx // len(bank)])
    return torch.cat(errors).permute(1, 2, 0), torch.cat(origins).T


@torch.no_grad()
def surprise(net, query):
    # The classifier sees appearance alone. The target address enters only the loss.
    n = query.shape[1]
    losses = []
    for batch in query.split(16):
        logits = net(batch)
        losses.append(-logits.log_softmax(-1).diagonal(dim1=1, dim2=2))
    return torch.cat(losses).reshape(len(query), 1, n)


def unexpected(loss, reference):
    return ((loss - reference.mean(0)) / reference.std(0).clamp_min(0.2)).relu()
