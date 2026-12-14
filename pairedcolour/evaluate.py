"""Paired patient bootstrap, conditional on the fitted models."""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from . import MODES, OUTPUT
from .fusion import run

CRITERIA = MODES + ("all7", "incomplete6", "with_B4", "worst7", "balanced")
METRICS = ("auc", "brier", "sensitivity", "specificity")
CONTROLS = ("MatchedConcat", "DualMean", "Paired", "TriUniform", "TriRGB",
            "PairedRGB", "TriIntensity", "PairedIntensity", "ScaleMean")
CONTRASTS = ("PairedColour", "TriFamily", "MarginMix")


def numbers(g):
    return g.y.to_numpy(int), g.p.to_numpy(float), g.threshold.to_numpy(float)


def describe(g):
    y, p, t = numbers(g)
    n = len(y)
    a = int(y.sum())
    b = n - a
    tp = int(y @ (p >= t))
    tn = int((1 - y) @ (p < t))
    fp, fn = b - tn, a - tp

    def div(k, m):
        return k / m if m else np.nan

    sn = div(tp, a)
    sp = div(tn, b)
    return dict(
        n=n, patients=g.patient.nunique(), malignant=a, prevalence=a / n,
        auc=div(rankdata(p) @ y - a * (a + 1) / 2, a * b),
        ap=average_precision_score(y, p) if a else np.nan,
        brier=np.mean((p - y) ** 2),
        ece10=abs(np.bincount(np.minimum(9, (10 * p).astype(int)), p - y)).sum() / n,
        log_loss=-np.mean(np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1))),
        threshold=t.mean(), sensitivity=sn, specificity=sp, balanced_accuracy=(sn + sp) / 2,
        accuracy=(tp + tn) / n, ppv=div(tp, tp + fp), npv=div(tn, tn + fn),
        f1=div(2 * tp, 2 * tp + fp + fn),
        mcc=div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tn + fn) * a * b)),
        tp=tp, fp=fp, tn=tn, fn=fn
    )


def weighted(y, p, t, counts):
    """Count concordant positive-negative pairs with half-credit for ties."""
    pos = y.astype(bool)
    neg = ~pos
    hit = p >= t
    order = p.argsort(kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(p[order]) != 0])
    numerator = (p - y) ** 2
    out = []
    for i in range(0, len(counts), 384):
        w = counts[i:i + 384].astype(float)
        wsort = w[:, order]
        good = np.add.reduceat(wsort * pos[order], start, axis=1)
        bad = np.add.reduceat(wsort * neg[order], start, axis=1)
        a = good.sum(1)
        b = bad.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            auc = np.einsum("ij,ij->i", good, bad.cumsum(1) - .5 * bad) / (a * b)
            br = w @ numerator / (a + b)
            sn = (w @ (pos & hit)) / a
            sp = (w @ (neg & ~hit)) / b
        out.append(np.column_stack((auc, br, sn, sp)))
    return np.vstack(out)


def groups(q):
    """Summarize each bootstrap draw before comparing methods within that draw."""
    worst = q.min(axis=0)
    worst[:, 1] = q[:, :, 1].max(axis=0)
    incomplete = q[:6].mean(0)
    return np.concatenate((q, np.stack([
        q.mean(0), incomplete, q[[0, 3, 4, 6]].mean(0), worst, .5 * (q[-1] + incomplete)
    ])))


def summarize(g):
    assert g.case.nunique() == 246 and g.patient.eq(g.case).all()
    assert g.groupby("case").outer.nunique().eq(1).all()
    assert g.groupby("case").y.nunique().eq(1).all()
    assert g.groupby(["model", "scenario"]).size().eq(246).all()
    assert not g.duplicated(["case", "model", "scenario"]).any()
    assert g.p.between(0, 1).all() and g.threshold.between(0, 1).all()
    per_fold = pd.DataFrame([
        dict(outer=k[0], model=k[1], scenario=k[2], **describe(z))
        for k, z in g.groupby(["outer", "model", "scenario"])
    ])
    per_fold.to_csv(OUTPUT / "cv_folds.csv", index=False)
    agg = {}
    rng = np.random.default_rng(99887)
    for _, h in g.groupby("outer"):
        cases = np.sort(h.case.unique())
        k = len(cases)
        assert k in (49, 50)
        counts = rng.multinomial(k, np.full(k, 1. / k), size=5000).astype(np.int16)
        counts = np.vstack([np.ones(k, np.int16), counts])
        for model, q in h.groupby("model"):
            scores = []
            for sc in MODES:
                a = q[q.scenario == sc].sort_values("case")
                assert np.array_equal(cases, a.case.to_numpy())
                scores.append(weighted(*numbers(a), counts))
            agg.setdefault(model, []).append(groups(np.stack(scores)))

    rows, pairs = [], []
    for name, v in agg.items():
        x = np.stack(v)
        assert len(x) == 5
        for k, scenario in enumerate(CRITERIA):
            for j, metric in enumerate(METRICS):
                estimates = x[:, k, 0, j]
                avg = x[:, k, :, j].mean(0)
                rows.append([name, scenario, metric, avg[0],
                             *np.nanquantile(avg[1:], [.025, .975]), *estimates])
                if name not in CONTRASTS:
                    continue
                for ref in CONTROLS:
                    delta = x[:, k, :, j] - np.stack(agg[ref])[:, k, :, j]
                    mean = delta.mean(0)
                    oriented = delta[:, 0] if metric != "brier" else -delta[:, 0]
                    wins = int((oriented > 1.e-9).sum())
                    pairs.append([name, ref, scenario, metric, mean[0],
                                  *np.nanquantile(mean[1:], [.025, .975]), wins, *delta[:, 0]])
    folds = ["fold1", "fold2", "fold3", "fold4", "fold5"]
    cols = ["model", "scenario", "metric", "mean", "lo", "hi"] + folds
    summary = pd.DataFrame(rows, columns=cols)
    summary.to_csv(OUTPUT / "cv_summary.csv", index=False)
    cols = ["model", "ref_model", "scenario", "metric", "delta", "delta_lo", "delta_hi", "wins"]
    pd.DataFrame(pairs, columns=cols + folds).to_csv(OUTPUT / "cv_contrasts.csv", index=False)
    table = summary.query("model == 'PairedColour' and scenario in ['all7', 'BDE']")
    print(table.iloc[:, :6].round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--stats-only", action="store_true",
                        help="Reuse a five-seed ensemble already in work/results")
    args = parser.parse_args()
    if args.stats_only:
        scores = pd.read_csv(OUTPUT / "cv_ensemble.csv", float_precision="round_trip")
    else:
        scores = run(args.workers)
    summarize(scores)


if __name__ == "__main__":
    main()
