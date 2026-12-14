"""Check reference tables and optionally compare numerical output from a rerun."""
import argparse
import numpy as np
import pandas as pd

from . import OUTPUT, REFERENCE, MODES
from .evaluate import CONTROLS, CONTRASTS, CRITERIA, METRICS


TABLES = {
    "cv_summary.csv": ["model", "scenario", "metric"],
    "cv_contrasts.csv": ["model", "ref_model", "scenario", "metric"],
    "cv_folds.csv": ["outer", "model", "scenario"]
}
FOLDS = [f"fold{i}" for i in range(1, 6)]


def verify(path):
    def read(file):
        d = pd.read_csv(path / file)
        assert not d.duplicated(TABLES[file]).any()
        return d

    a = read("cv_summary.csv")
    b = read("cv_contrasts.csv")
    t = read("cv_folds.csv")
    assert len(t) == 16 * 7 * 5
    assert len(a) == 16 * len(CRITERIA) * len(METRICS)
    assert len(b) == len(CONTROLS) * len(CONTRASTS) * len(CRITERIA) * len(METRICS)
    assert t.groupby(["model", "scenario"]).patients.sum().eq(246).all()
    assert t.groupby(["model", "scenario"]).malignant.sum().eq(103).all()
    assert np.allclose(t.tp + t.tn + t.fp + t.fn, t.patients)
    assert np.allclose(t.tp / (t.tp + t.fn), t.sensitivity)
    assert np.allclose(t.tn / (t.tn + t.fp), t.specificity)
    assert np.allclose(a[FOLDS].mean(axis=1), a["mean"], atol=1e-12)
    assert np.allclose(b[FOLDS].mean(axis=1), b.delta, atol=1e-12)
    summary = a.set_index(TABLES["cv_summary.csv"])[FOLDS]
    for (model, scenario), group in t.groupby(["model", "scenario"]):
        for metric in METRICS:
            x = group.sort_values("outer")[metric].to_numpy()
            assert np.allclose(summary.loc[model, scenario, metric], x, atol=1e-12)
    for (model, metric), group in a.groupby(["model", "metric"]):
        x = group.set_index("scenario")[FOLDS]
        assert np.allclose(x.loc[list(MODES)].mean(), x.loc["all7"])
        assert np.allclose(x.loc[list(MODES[:-1])].mean(), x.loc["incomplete6"])
    for row in b.itertuples():
        diff = (summary.loc[row.model, row.scenario, row.metric].to_numpy()
                - summary.loc[row.ref_model, row.scenario, row.metric].to_numpy())
        assert np.allclose(diff, [getattr(row, f) for f in FOLDS], atol=1e-12)
        assert row.wins == sum((diff if row.metric != "brier" else -diff) > 1.e-9)
    print(f"{path}: {len(t)} fold rows, {len(a)} summaries and {len(b)} contrasts verified")


def compare(strict=False):
    for file, keys in TABLES.items():
        def get(path):
            return pd.read_csv(path / file).set_index(keys).sort_index()
        a, b = get(REFERENCE), get(OUTPUT)
        assert a.index.equals(b.index) and a.columns.equals(b.columns)
        print(f"{file} maximum absolute differences by column")
        print((a - b).abs().max().to_string())
        if strict:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    verify(REFERENCE)
    if args.compare or args.strict:
        verify(OUTPUT)
        compare(args.strict)
