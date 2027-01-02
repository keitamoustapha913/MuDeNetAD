"""Learn whole-site and partial loss from healthy foreground masks."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def regions(ids):
    result = []
    for i in range(ids.max() + 1):
        y, x = np.where(ids == i)
        if not len(x):
            raise ValueError("Empty position")
        box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
        result.append((box, ids[box] == i))
    return result


def crops(mask, boxes):
    return np.stack(
        [
            cv.resize(
                (mask[box] & inside).astype("f"), (32, 32), interpolation=cv.INTER_AREA
            )
            for box, inside in boxes
        ]
    )


def edits(bank, batch, soft=False, preserve="none"):
    first = bank[torch.randint(len(bank), (batch,))]
    second = bank[torch.randint(len(bank), (batch,))]
    x, other = (first, second) if bank.ndim == 3 else (first[:, 0], second[:, 0])
    kind = torch.randint(4, (batch,))
    # Remove a random fraction along a random direction through the foreground.
    direction = torch.randn(batch, 2)
    coord = torch.arange(x.size(-1))
    proj = (
        direction[:, 0, None, None] * coord[:, None]
        + direction[:, 1, None, None] * coord
    )
    lo = proj.masked_fill(x < 0.5, torch.inf).flatten(1).amin(1)
    hi = proj.masked_fill(x < 0.5, -torch.inf).flatten(1).amax(1)
    boundary = lo + (hi - lo) * (0.1 + 0.55 * torch.rand(batch))
    margin = boundary[:, None, None] - proj
    scale = direction.norm(dim=1)[:, None, None].clamp_min(1e-6)
    remove = (0.5 + margin / scale).clamp(0, 1) if soft else margin > 0
    lost = x * remove
    combined = torch.maximum(x, other)
    idx = torch.arange(batch)
    observed = torch.stack([x, torch.zeros_like(x), combined, x - lost], 1)[idx, kind]
    target = torch.stack([torch.zeros_like(x), torch.ones_like(x), combined, lost], 1)[
        idx, kind
    ]
    if bank.ndim == 3:
        return observed[:, None], kind, target
    detail = first[:, 1:]
    extra = second[:, 1:]
    blank, overlay, kept = edit_detail(detail, extra, x, other, remove, preserve)
    features = torch.stack([detail, blank, overlay, kept], 1)[idx, kind]
    return torch.cat([observed[:, None], features], 1), kind, target


def edit_detail(detail, extra, x, other, remove, preserve):
    """Leave residual brightness unchanged outside the edited silhouette."""
    if preserve not in ("none", "vacancy", "cut", "both", "all"):
        raise ValueError(preserve)
    # Zero residual restores the healthy median only at the removed pixels.
    support = (x > 0)[:, None]
    blank = (
        detail.masked_fill(support, 0)
        if preserve in ("vacancy", "both", "all")
        else torch.zeros_like(detail)
    )
    erased = remove.float()[:, None]
    if preserve in ("cut", "both", "all"):
        erased = erased * support
    kept = detail * (1 - erased)
    replace = extra.abs() > detail.abs()
    if preserve == "all":
        replace = replace & (other > 0)[:, None]
    return blank, torch.where(replace, extra, detail), kept


class EditNet(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(1, 12, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(12, 24, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 2, dilation=2),
            nn.ReLU(),
        )
        self.classify = nn.Linear(32, 4)
        self.decode = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 1),
            nn.PixelShuffle(4),
        )

        if channels > 1:
            # Preserve the original initialization and edit stream.
            with torch.random.fork_rng(devices=[]):
                layer = nn.Conv2d(channels, 12, 3, 2, 1)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:, :1].copy_(self.encode[0].weight)
                layer.bias.copy_(self.encode[0].bias)
            self.encode[0] = layer

    def forward(self, x):
        z = self.encode(x)
        return self.classify(z.mean((2, 3))), self.decode(z)[:, 0]


@torch.random.fork_rng(devices=[])
def train_net(bank, seed, steps=700, soft=False, dedicated=False, preserve="none"):
    torch.manual_seed(seed)
    bank = torch.from_numpy(bank)
    foreground = bank if bank.ndim == 3 else bank[:, 0]
    bank = bank[(foreground >= 0.5).flatten(1).any(1)]
    net = EditNet(1 if bank.ndim == 3 else bank.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        x, kind, truth = edits(bank, 48, soft, preserve)
        scores, mask = net(x)
        loss = F.cross_entropy(scores, kind)
        if dedicated:
            loss = loss + partial_loss(mask, truth, kind)
        else:
            loss = loss + F.binary_cross_entropy_with_logits(
                mask, truth, pos_weight=torch.tensor(3.0)
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def infer(net, bank):
    batch = torch.from_numpy(bank)
    scores, mask = net(batch[:, None] if batch.ndim == 3 else batch)
    return (scores[:, 1:] - scores[:, :1]).numpy(), mask.numpy()


def localize(material, boxes, scores, masks, limit):
    whole = np.zeros_like(material)
    damage = np.zeros_like(material)
    for (box, inside), row, mask in zip(boxes, scores, masks, strict=True):
        k = row.argmax()
        if row[k] <= max(0, limit[k]):
            continue
        if k == 0:
            whole[box] |= inside
        elif k == 1:
            whole[box] |= inside & material[box]
        else:
            damage[box] |= inside & (cv.resize(mask, inside.shape[::-1]) > 0)
    return whole, damage


@torch.random.fork_rng(devices=[])
@torch.no_grad()
def challenge(net, bank, limit, seed, soft, preserve="none"):
    """Reuse the same held-out edits across both training variants."""
    torch.manual_seed(seed + 1000)
    x, kind, truth = edits(torch.from_numpy(bank), 1024, soft, preserve)
    scores, mask = infer(net, x.numpy())
    idx = kind.numpy() == 3
    alarm = (scores.argmax(1) == 2) & (scores[:, 2] > max(0, limit[2]))
    pred = (mask[idx] > 0) & alarm[idx, None, None]
    actual = truth[idx].numpy() > 0.5
    return (
        int(idx.sum()),
        int(alarm[idx].sum()),
        100 * 2 * (pred & actual).sum() / (pred.sum() + actual.sum()),
    )


def partial_loss(mask, truth, kind):
    """Supervise the decoder only where its output is used at inference."""
    weight = (kind == 3).float()
    pred = mask.sigmoid()
    overlap = (pred * truth).sum((1, 2))
    total = (pred + truth).sum((1, 2))
    dice = 1 - (2 * overlap + 1) / (total + 1)
    pixel = F.binary_cross_entropy_with_logits(
        mask, truth, pos_weight=mask.new_tensor(3.0), reduction="none"
    ).mean((1, 2))
    return ((dice + pixel) * weight).sum() / weight.sum().clamp_min(1)
