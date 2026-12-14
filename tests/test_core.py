"""CPU checks using synthetic values or the study's aggregate statistics."""
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from pairedcolour import REFERENCE
from pairedcolour.evaluate import weighted, groups
from pairedcolour.fusion import calibration, kernel, kernel_scores, reliability
from pairedcolour.prepare import rotations
from pairedcolour.verify import verify


class StudyTests(unittest.TestCase):
    def test_aggregate_consistency(self):
        verify(REFERENCE)

    def test_folds(self):
        cases = pd.DataFrame({"case": np.arange(246), "y": np.arange(246) < 103})
        split = rotations(cases)
        self.assertEqual(len(split), 5 * 246)
        self.assertTrue(split[split.subset == "test"].case.value_counts().eq(1).all())
        for _, g in split.groupby("outer"):
            self.assertEqual(len(g[g.subset == "validation"]), 25)
            self.assertEqual(g.case.nunique(), len(g))
            self.assertTrue(g[g.subset != "train"].inner.eq(-1).all())
            self.assertEqual(set(g[g.subset == "train"].inner), set(range(5)))

    def test_weighted_auroc_ties(self):
        y = np.array([0, 1, 1, 0, 0, 1])
        p = np.array([.2, .2, .7, .1, .7, .6])
        w = np.array([[1, 1, 1, 1, 1, 1], [3, 1, 0, 2, 1, 1], [1, 0, 0, 1, 1, 0]])
        a = weighted(y, p, np.full(len(y), .5), w)
        for i in range(2):
            yr, pr = np.repeat(y, w[i]), np.repeat(p, w[i])
            self.assertAlmostEqual(a[i, 0], roc_auc_score(yr, pr))
            self.assertAlmostEqual(a[i, 1], np.mean((yr - pr) ** 2))
            self.assertAlmostEqual(a[i, 2], np.mean(pr[yr == 1] >= .5))
            self.assertAlmostEqual(a[i, 3], np.mean(pr[yr == 0] < .5))
        self.assertTrue(np.isnan(a[2, 0]))

    def test_reliability(self):
        logits = np.array([[-2., 0., 3.], [2., 0., -3.]])
        w = reliability(logits, np.array([0, 1]))
        self.assertTrue(w[0] > w[1] > w[2])
        self.assertTrue(np.all(w >= .25 / 3))
        self.assertAlmostEqual(sum(w), 1.)
        single = reliability(logits[:, :1], np.array([0, 1]))
        self.assertEqual(single[0], 1.)

    def test_no_outer_case_in_kernel_center(self):
        x = np.random.default_rng(2).normal(size=(16, 7))
        train, evaluate = np.arange(10), np.arange(10, 16)
        inner = train % 5
        y = train % 2
        k1 = kernel(x, train)
        x[15] *= -100
        k2 = kernel(x, train)
        np.testing.assert_equal(k1[:15], k2[:15])
        p1 = kernel_scores(k1, train, evaluate, inner, y)
        p2 = kernel_scores(k2, train, evaluate, inner, y)
        np.testing.assert_allclose(p1[:15], p2[:15])
        modified = y.copy()
        modified[inner == 0] = 1 - y[inner == 0]
        p3 = kernel_scores(k1, train, evaluate, inner, modified)
        np.testing.assert_allclose(p1[train[inner == 0]], p3[train[inner == 0]])

    def test_calibration(self):
        val = pd.DataFrame({"raw": np.linspace(-2., 2., 25), "y": [0, 1] * 12 + [1]})
        a, b, threshold = calibration(val)
        self.assertTrue(.05 <= a <= 8)
        self.assertTrue(-4 <= b <= 4)
        p = expit(a * val.raw[val.y == 1] + b)
        self.assertEqual(threshold, np.sort(p)[int(.1 * len(p))])
        self.assertGreaterEqual((p >= threshold).mean(), .9)

    def test_summary_order(self):
        toy = np.arange(7 * 3 * 4).reshape(7, 3, 4)
        agg = groups(toy)
        np.testing.assert_allclose(agg[7], toy.mean(0))
        np.testing.assert_allclose(agg[8], toy[:6].mean(0))
        np.testing.assert_allclose(agg[9], toy[[0, 3, 4, 6]].mean(0))
        np.testing.assert_allclose(agg[10, :, 0], toy[:, :, 0].min(0))
        np.testing.assert_allclose(agg[10, :, 1], toy[:, :, 1].max(0))
        np.testing.assert_allclose(agg[11], .5 * (toy[6] + toy[:6].mean(0)))


if __name__ == "__main__":
    unittest.main()
