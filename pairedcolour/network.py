"""Patient-level network, missing-input simulation and utility estimation."""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import CACHE, MODES, WEIGHTS

BATCH = 19
EPOCHS = 18


class Paired(nn.Module):
    def __init__(self):
        super().__init__()
        net = torchvision.models.resnet18()
        net.load_state_dict(torch.load(WEIGHTS / "r18.pth", map_location="cpu", weights_only=True))
        net.fc = nn.Identity()
        self.encoder = net
        self.shared = nn.Linear(512, 1)
        self.residual = nn.Linear(512, 3)
        self.quality = nn.Sequential(nn.LayerNorm(512), nn.Dropout(.25), nn.Linear(512, 1))
        self.gate = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        present = [[m in sc for m in "BDE"] for sc in MODES]
        self.register_buffer("avail", torch.tensor(present, dtype=torch.float32)[None, :, :])
        self.register_buffer("code", torch.eye(3)[None, None, :, :])

    def fuse(self, z, q, disp):
        """Apply all seven presence masks to each set of three model margins."""
        mask = self.avail
        count = mask.sum(-1, keepdim=True)
        zz = z[:, None, :]
        mean = (zz * mask).sum(-1, keepdim=True) / count
        omitting = mean + (mean - zz) / (count - 1).clamp_min(1)
        inputs = torch.stack(torch.broadcast_tensors(
            q[:, None, :], disp[:, None, :], zz.abs(), mean.abs(),
            (zz - mean).abs(), zz * mean / 4
        ), dim=-1)
        code = self.code.expand(*inputs.shape[:3], 3)
        utility = torch.tanh(self.gate(torch.cat([inputs, code], dim=3)).squeeze(-1))
        alpha = utility.masked_fill(mask == 0, -torch.inf).softmax(-1)
        weights = .75 * alpha + .25 * mask / count
        pooled = (weights * zz).sum(-1)
        return pooled, mean.squeeze(-1), omitting, utility, weights

    def forward(self, x, pool, patients, mirror=False):
        with torch.autocast("cuda", torch.bfloat16):
            f = self.encoder(x).float()
            if mirror:
                f = (f + self.encoder(x.flip(3)).float()) * .5
        h = (pool @ f).reshape(patients, 3, 512)
        z = self.shared(h).squeeze(-1) + .35 * self.residual(h).diagonal(dim1=1, dim2=2)
        fz = self.shared(f).flatten()
        spread = ((pool @ fz.square()) - (pool @ fz).square()).clamp_min(0).reshape(patients, 3)
        quality = self.quality(h.detach()).squeeze(-1)
        return self.fuse(z, quality, spread.detach().log1p())


def transform(x, augment, owner, n):
    x = x.permute(0, 3, 1, 2).float() / 255.
    if augment:
        # Use one geometric transform for all frames of a single case.
        u = torch.rand((n, 5), device=x.device)[owner].T
        scale = .84 + .17 * u[0]
        ang = (u[1] - .5) * .36
        a, b, flip = ang.cos() * scale, ang.sin() * scale, (u[2] > .5).float() * 2 - 1
        theta = torch.stack([a * flip, -b, (u[3] - .5) * .12,
                             b * flip, a, (u[4] - .5) * .12], 1).view(-1, 2, 3)
        grid = F.affine_grid(theta, (len(x), 3, 256, 256), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")
        v = torch.rand((2, len(x), 1, 1, 1), device=x.device)
        x = (x * (.85 + .30 * v[0]) + .08 * (v[1] - .5)).clamp(0, 1)
    else:
        x = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False)
    mu = x.new_tensor([.485, .456, .406])[None, :, None, None]
    sd = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((x - mu) / sd).contiguous(memory_format=torch.channels_last)


class Bags:
    def __init__(self):
        d = pd.read_csv(CACHE / "manifest.csv")
        self.x = torch.tensor(np.load(CACHE / "images.npy"), device="cuda")
        assert len(d) == len(self.x)
        self.slots = {k: [g.index[g["mod"] == m].to_numpy() for m in "BDE"]
                      for k, g in d.groupby("case")}
        self.labels = d.groupby("case").y.first().to_dict()

    def batch(self, keys, aug):
        slots = [s for k in keys for s in self.slots[k]]
        ix = np.concatenate(slots)
        group = np.repeat(np.arange(len(slots)), [len(s) for s in slots])
        tmp = torch.as_tensor(np.stack([ix, group]), device="cuda")
        pool = torch.zeros((len(slots), len(ix)), device="cuda")
        pool.scatter_(0, tmp[1:2], 1.)
        pool = pool / pool.sum(1, keepdim=True)
        x = transform(self.x[tmp[0]], aug, tmp[1] // 3, len(keys))
        return x, pool, len(keys)


def objective(net, x, pool, n, y):
    fused, mean, without, utility, _ = net(x, pool, n)
    target = y[:, None] * .96 + .02
    bce = F.binary_cross_entropy_with_logits(fused, target.expand_as(fused), reduction="none")
    # Learn a signed change in Brier error. Use only the four multi-mode subsets.
    with torch.no_grad():
        change = ((without.sigmoid() - y[:, None, None]).square()
                  - (mean.sigmoid() - y[:, None]).square()[:, :, None])
        value = torch.tanh(5 * change)
    mask = net.avail[:, 3:, :]
    aux = (((utility[:, 3:, :] - value[:, 3:, :]) ** 2) * mask).sum() / (n * mask.sum())
    total = (.45 * bce[:, :3].mean() + .25 * bce[:, 3:6].mean()
             + .30 * bce[:, 6].mean() + .12 * aux)
    return total, aux


def chunks(keys):
    return np.array_split(keys, math.ceil(len(keys) / BATCH))


@torch.inference_mode()
def predict(net, bags, ids, seed):
    net.eval()
    rows = []
    for keys in chunks(ids):
        pred, avg, _, _, weight = net(*bags.batch(keys, False), mirror=True)
        z = torch.cat([pred[:, :, None], avg[:, :, None], weight], 2).cpu().numpy()
        for case, vals in zip(keys, z):
            for sc, (a, b, wb, wd, we) in zip(MODES, vals):
                rows.append((case, seed, sc, a, "Paired", b, wb, wd, we))
    res = pd.DataFrame(rows, columns="case seed scenario raw model mean_raw weight_B weight_D weight_E".split())
    cols = ["weight_B", "weight_D", "weight_E"]
    assert np.isfinite(res[["raw", "mean_raw"] + cols].values).all()
    assert np.allclose(res[cols].sum(axis=1), 1, atol=1e-6)
    for m in "BDE":
        assert (res.loc[~res.scenario.str.contains(m), "weight_" + m] == 0).all()
        single = res[res.scenario == m]
        assert np.allclose(single.raw, single.mean_raw)
    # Randomizing an unavailable branch cannot alter the observed subset margin.
    values = [torch.randn((4, 3), device="cuda") for _ in range(3)]
    base = net.fuse(*values)[0]
    for j in range(7):
        keep = net.avail[:, j, :]
        altered = [t * keep + (1 - keep) * torch.randn_like(t) * 5 for t in values]
        assert torch.allclose(net.fuse(*altered)[0][:, j], base[:, j], atol=1e-6, rtol=1e-5)
    return res
