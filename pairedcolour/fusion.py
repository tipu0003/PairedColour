"""Multiscale kernels, cross-fitted reliability, controls and calibration."""
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from . import CACHE, MODES, OUTPUT, SEEDS
from .prepare import check_rotations


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-8)


def patient_features(seed):
    rng = np.random.default_rng(seed)
    frames = pd.read_csv(CACHE / "manifest.csv")
    cases = frames.drop_duplicates("case")[["case", "y"]].reset_index(drop=True)
    cases["cohort"] = "US3M"
    ix = pd.Series(np.arange(len(cases)), index=cases.case).loc[frames.case].to_numpy()

    def pool(feat, mode):
        take = frames["mod"].values == mode
        out = np.zeros((len(cases), feat.shape[1]), np.float32)
        np.add.at(out, ix[take], feat[take])
        return norm(out)

    blocks = {}
    # Use the same channel subset across matching transformations within each encoder.
    for encoder in ("dino", "conv"):
        cols = None
        for kind in ("raw", "crop"):
            x = np.load(CACHE / f"{encoder}_{kind}.npy", mmap_mode="r")[frames.index]
            if cols is None:
                cols = rng.choice(x.shape[1], int(.88 * x.shape[1]), replace=False)
            blocks[encoder, kind] = norm(x[:, cols])

    for encoder in ("dino", "conv"):
        with np.load(CACHE / f"colour_{encoder}.npz") as z:
            assert np.array_equal(z["idx"], frames.index)
            width = z["medium"].shape[1]
            cols = rng.choice(width, int(.88 * width), replace=False)
            for kind in ("medium", "zoom", "intensity", "chroma"):
                blocks[encoder, kind] = norm(z[kind][:, cols])

    def pair(kind):
        return norm(np.hstack([blocks[enc, kind] for enc in ("dino", "conv")]))

    features = {k: pair(k) for k in ("medium", "zoom", "intensity", "chroma")}
    features["original"] = norm(.65 * pair("raw") + .35 * pair("crop"))
    return cases, {(m, k): pool(x, m) for k, x in features.items() for m in "BDE"}


def kernel(x, train):
    """Return a rectangular similarity matrix. Only outer training cases define its centre."""
    x = x.astype(np.float64)
    x = norm(x - x[train].mean(0))
    return x @ x[train].T


def kernel_scores(matrix, train, evaluate, inner, y, alpha=.6):
    """Build margins for outer validation/test cases and held-out inner cases."""
    p = np.zeros(len(matrix))
    for fold in (-1, 0, 1, 2, 3, 4):
        fit = np.flatnonzero(inner != fold) if fold != -1 else np.arange(len(train))
        apply = evaluate if fold == -1 else train[inner == fold]
        base = y[fit].mean()
        system = matrix[np.ix_(train[fit], fit)] + np.eye(len(fit)) * alpha
        p[apply] = base + matrix[np.ix_(apply, fit)] @ np.linalg.solve(system, y[fit] - base)
    return (p - .5) * 5


def paired_margins(cases, outer, seed):
    # One prediction per training case comes from its assigned held-out inner fold.
    # The remaining predictions come from a full outer training fit, with no test labels.
    tables = []
    for k in [0, 1, 2, 3, 4, 5 + SEEDS.index(seed)]:
        item = pd.read_csv(CACHE / f"outer{outer}_{k}.csv")
        keep = cases.fold.eq(k) if k < 5 else cases.split.ne("train")
        assert set(item.case) == set(cases.loc[keep, "case"])
        assert item.seed.eq(SEEDS[k % 5]).all()
        tables.append(item)
    pool = pd.concat(tables, ignore_index=True)
    assert len(pool) == 246 * 7
    scores = pool.pivot(index="case", columns="scenario", values="raw").reindex(cases.case)
    assert set(scores.columns) == set(MODES) and np.isfinite(scores.values).all()
    return scores


def reliability(singles, y):
    """One weight vector per outer training set and available subset."""
    mse = ((expit(singles) - y[:, None]) ** 2).mean(0)
    w = np.exp(-10 * (mse - mse.min()))
    return .75 * w / w.sum() + .25 / len(w)


def fitted_controls(v, train, y):
    # Alternative nonnegative stacking and minimum residual second-moment fits.
    prior = np.array([.25, .125, .125, .125, .375])

    def objective(w):
        q = v[train] @ w
        return np.mean(np.logaddexp(0, q) - q * y) + .045 * np.sum((w - prior) ** 2)

    opt = minimize(objective, prior, bounds=[(0, 1.4)] * len(prior))
    errors = expit(v[train]) - y[:, None]
    cov = errors.T @ errors / len(y)

    def robust(w):
        return w @ cov @ w + .012 * np.square(w - prior).sum()

    other = minimize(robust, prior, method="SLSQP", bounds=[(0, 1)] * len(prior),
                     constraints=dict(type="eq", fun=lambda w: w.sum() - 1), tol=1e-10)
    assert opt.success and other.success
    return v @ other.x, v @ opt.x


def calibration(g):
    """Fit slope, offset and a high-sensitivity threshold using the 25 calibration cases."""
    x = g.raw.to_numpy()
    y = g.y.to_numpy()

    def loss(ab):
        a, b = ab
        z = x * a + b
        return (np.logaddexp(0, z) - y * z).sum() + .5 * ((a - 1) ** 2 + b * b)

    r = minimize(loss, [1., 0], bounds=[(.05, 8), (-4, 4)], method="L-BFGS-B")
    assert r.success
    a, b = r.x
    p = expit(a * x + b)
    positive = np.sort(p[y == 1])
    return float(a), float(b), float(positive[int(.10 * len(positive))])


def evaluate_seed(seed, outer):
    cases, z = patient_features(seed)
    rotations = pd.read_csv(OUTPUT / "rotations.csv")
    check_rotations(rotations)
    split = rotations[rotations.outer == outer].set_index("case").loc[cases.case]
    assert np.array_equal(cases.y.values, split.y.values)
    cases["split"] = split.subset.values
    cases["fold"] = split.inner.values
    is_train = cases.split.eq("train").to_numpy()
    train = np.flatnonzero(is_train)
    evaluate = np.flatnonzero(~is_train)
    y = cases.y.values[train]
    assert len(train) in (171, 172)
    inner = cases.fold.values[train]
    scores = paired_margins(cases, outer, seed)

    def predict(k, alpha=.6):
        return kernel_scores(k, train, evaluate, inner, y, alpha)

    kernels = {k: kernel(x, train) for k, x in z.items()}
    shape, colour, scales = {}, {}, {}
    for m in "BDE":
        scales[m] = (.5 * kernels[m, "original"]
                     + .25 * (kernels[m, "medium"] + kernels[m, "zoom"]))
        shape[m] = .7 * scales[m] + .3 * kernels[m, "intensity"]
        if m == "B":
            colour[m] = shape[m]
        else:
            colour[m] = (.60 * scales[m] + .20 * kernels[m, "intensity"]
                         + .20 * kernels[m, "chroma"])

    rows = []
    for s in MODES:
        raw = scores[s].values
        singles = np.stack([scores[m].values for m in s], axis=1)
        w = reliability(singles[train], y)

        def mix(k):
            return predict(sum(v * k[m] for v, m in zip(w, s)))

        pref = mix(colour)
        rgb = mix(scales)
        intensity = mix(shape)
        ref = predict(kernel(np.column_stack([z[m, "original"] for m in s]), train))
        multi = predict(np.mean([scales[m] for m in s], axis=0))
        h = np.mean([colour[m] for m in s], axis=0)
        if len(s) > 1:
            inter = np.mean([colour[a] * colour[b] for a, b in itertools.combinations(s, 2)], axis=0)
        else:
            inter = h
        chrom = predict(h)
        product = predict(.7 * h + .3 * inter, .42)
        v = np.stack([ref, multi, chrom, product, raw], axis=1)
        residual_mix, margin_mix = fitted_controls(v, train, y)
        methods = dict(
            PairedColour=.5 * (pref + raw), Paired=raw, PrecisionMix=pref,
            PairedRGB=.5 * (raw + rgb), PairedIntensity=.5 * (intensity + raw),
            MatchedConcat=ref, ScaleMean=multi, DualMean=.5 * ref + .5 * raw,
            Chroma=chrom, Interaction=product, ErrorCov=residual_mix, MarginMix=margin_mix,
            TriRGB=(rgb + raw + ref) / 3, TriIntensity=(intensity + raw + ref) / 3,
            TriUniform=(chrom + raw + ref) / 3, TriFamily=(pref + raw + ref) / 3
        )
        for name, values in methods.items():
            rows.append(cases.iloc[evaluate][["case", "cohort", "y", "split"]].assign(
                seed=seed, model=name, scenario=s, raw=values[evaluate]
            ))

    margins = pd.concat(rows, ignore_index=True)
    output = []
    for _, group in margins.groupby(["model", "scenario"]):
        val = group[group.split == "validation"]
        test = group[group.split == "test"]
        assert len(val) == 25 and len(test) in (49, 50)
        a, b, threshold = calibration(val)
        output.append(test.assign(a=a, b=b, threshold=threshold, p=expit(a * test.raw + b), outer=outer))
    return pd.concat(output, ignore_index=True)


def run(workers):
    jobs = [(s, i) for i in range(5) for s in SEEDS]
    with ThreadPoolExecutor(workers) as pool:
        d = pd.concat(list(pool.map(lambda args: evaluate_seed(*args), jobs)), ignore_index=True)
    assert d.groupby(["model", "scenario", "seed"]).case.nunique().eq(246).all()
    assert not d.duplicated(["case", "model", "scenario", "seed"]).any()
    assert len(d) == 246 * 7 * 5 * 16
    d.to_csv(OUTPUT / "cv_predictions.csv", index=False)
    g = d.groupby(["outer", "case", "model", "scenario"], as_index=False).agg(
        p=("p", "mean"), y=("y", "first"), threshold=("threshold", "mean")
    )
    g["patient"] = g.case
    g.to_csv(OUTPUT / "cv_ensemble.csv", index=False)
    return g
