import unittest

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ExpectedLossAssumptions
from src.data_loader import FEATURES
from src.features import CreditFeatureTransformer
from src.modeling import approximate_shap, economic_deciles, positive_probability, risk_metrics


def sample_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.uniform(0.1, 2, size=(100, len(FEATURES))), columns=FEATURES)
    X.loc[X.index[::4], "MonthlyIncome"] = np.nan
    X.loc[X.index[::10], "NumberOfDependents"] = np.nan
    X.loc[X.index[::15], "NumberOfTimes90DaysLate"] = 96
    y = np.array([0, 1] * 50)
    return X, y


class ModelingTests(unittest.TestCase):
    def test_calibrated_pipeline_outputs_finite_probabilities(self):
        X, y = sample_data()
        pipeline = Pipeline([
            ("features", CreditFeatureTransformer()),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ])
        model = CalibratedClassifierCV(
            pipeline, cv=StratifiedKFold(5, shuffle=True, random_state=42),
            method="sigmoid", ensemble=False,
        ).fit(X.iloc[:80], y[:80])
        p = positive_probability(model, X.iloc[80:])
        self.assertEqual(len(p), 20)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertTrue(all(np.isfinite(v) for v in risk_metrics(y[80:], p).values()))

    def test_metrics_and_decile_aggregation(self):
        y = np.array([0, 1] * 10)
        p = np.linspace(0.05, 0.95, 20)
        metrics = risk_metrics([0, 0, 1, 1], [.1, .2, .8, .9])
        self.assertEqual(metrics["roc_auc"], 1)
        self.assertEqual(metrics["gini"], 1)
        self.assertEqual(metrics["ks"], 1)
        self.assertEqual(risk_metrics([0, 0, 1, 1], [.8, .9, .1, .2])["ks"], 1)
        result = economic_deciles(y, p, ExpectedLossAssumptions(ead=100, lgd=0.4))
        self.assertEqual(len(result), 10)
        self.assertEqual(result["n"].sum(), 20)
        self.assertAlmostEqual(result["illustrative_el"].sum(), p.sum() * 100 * 0.4)

    def test_invalid_probability_is_rejected(self):
        for p in ([0.2, np.nan], [0.2, 1.1], [0.2, -0.1]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                risk_metrics([0, 1], p)
        with self.assertRaises(ValueError):
            economic_deciles([0, 1], [0.2, 0.3], ExpectedLossAssumptions(100, 0.5))

    def test_interventional_shap_adds_up_to_probability_difference(self):
        class AdditiveModel:
            classes_ = np.array([0, 1])

            def predict_proba(self, X):
                p = 0.1 + 0.2 * X["a"].to_numpy() + 0.3 * X["b"].to_numpy()
                return np.column_stack([1 - p, p])

        model = AdditiveModel()
        X = pd.DataFrame({"a": [1., 0.], "b": [0., 1.]})
        background = pd.DataFrame({"a": [0.], "b": [0.]})
        summary, values, baseline = approximate_shap(model, X, background, n_permutations=4)
        np.testing.assert_allclose(values, [[.2, 0], [0, .3]])
        np.testing.assert_allclose(baseline + values.sum(axis=1), positive_probability(model, X))
        self.assertEqual(summary.iloc[0]["feature"], "b")


if __name__ == "__main__":
    unittest.main()
