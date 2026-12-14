"""Train 25 inner cross-fits and 25 independent outer training fits."""
import argparse
import math
import random
import time

import numpy as np
import pandas as pd
import torch

from . import CACHE, OUTPUT, SEEDS
from .network import BATCH, EPOCHS, Paired, Bags, objective, chunks, predict
from .prepare import check_rotations

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def fit(bags, keys, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = Paired().cuda().to(memory_format=torch.channels_last)
    head = [v for k, v in net.named_parameters() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW([dict(params=net.encoder.parameters()), dict(params=head)],
                            weight_decay=.02, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [1.6e-4, 1.7e-3], epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(keys) / BATCH), pct_start=.16
    )
    logs = []
    for epoch in range(EPOCHS):
        tick = time.monotonic()
        net.train()
        scores = []
        for batch in chunks(np.random.permutation(keys)):
            y = torch.tensor([bags.labels[k] for k in batch], dtype=torch.float32, device="cuda")
            opt.zero_grad(set_to_none=True)
            loss, regularizer = objective(net, *bags.batch(batch, True), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            sched.step()
            scores.append(torch.stack([loss, regularizer]).detach())
        overall, utility = torch.stack(scores).mean(0).tolist()
        assert math.isfinite(overall)
        logs.append([seed, epoch + 1, len(keys), overall, utility, time.monotonic() - tick])
    return net, logs


def run(worker, workers, save):
    if not 0 <= worker < workers:
        raise ValueError("Invalid worker index")
    d = pd.read_csv(OUTPUT / "rotations.csv")
    check_rotations(d)
    bags = Bags()
    for outer, split in d.groupby("outer"):
        train = split.subset == "train"
        for k in range(10):
            if (10 * outer + k) % workers != worker:
                continue
            seed = SEEDS[k % 5]
            path = CACHE / f"outer{outer}_{k}.csv"
            if path.exists():
                print(f"Resuming from {path}", flush=True)
                continue
            keys = split.loc[train & (split.inner != k), "case"].to_numpy()
            ids = split.loc[(split.inner == k) if k < 5 else ~train, "case"].to_numpy()
            assert len(ids) and not set(keys).intersection(ids)
            assert not set(keys).intersection(split.loc[~train, "case"])
            print(f"Fold {outer+1}/5, fit {k+1}/10, seed {seed}, n={len(keys)}", flush=True)
            net, logs = fit(bags, keys, seed)
            result = predict(net, bags, ids, seed)
            if save and k >= 5:
                torch.save(net.state_dict(), path.with_suffix(".pt"))
            pd.DataFrame(logs, columns="seed epoch n_fit loss utility_mse seconds".split()).to_csv(
                OUTPUT / f"history_{outer}_{k}.csv", index=False
            )
            result.to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    run(args.worker, args.workers, args.save_checkpoints)
