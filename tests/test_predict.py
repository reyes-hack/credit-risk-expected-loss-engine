import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data_loader import FEATURES
from src.evaluate_plots import cumulative_distributions, decile_rates
from src.modeling import ks_statistic
from src.predict import load_model_reference, predict_csv, predict_records


class FakeModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = X["RevolvingUtilizationOfUnsecuredLines"].to_numpy()
        return np.column_stack([1 - p, p])


def customer(**changes):
    values = dict.fromkeys(FEATURES, 0)
    values.update(age=50, MonthlyIncome=5000, DebtRatio=0.2,
                  RevolvingUtilizationOfUnsecuredLines=0.05)
    values.update(changes)
    return values


def reference():
    p99 = dict.fromkeys(FEATURES, 10.0)
    p99.update(age=90, MonthlyIncome=20000)
    return {"pd_decile_cutoffs": np.arange(1, 10) / 10, "feature_p99": p99}


class PredictTests(unittest.TestCase):
    @patch("src.predict.load_model_reference", return_value=(FakeModel(), reference()))
    def test_record_and_csv_have_stable_band_and_warnings(self, _load):
        data = customer(MonthlyIncome=None, NumberOfTimes90DaysLate=96)
        first = predict_records(data)
        self.assertEqual(first.loc[0, "decil_riesgo"], 1)
        self.assertEqual(first.loc[0, "banda_riesgo"], "Bajo")
        self.assertIn("MonthlyIncome", first.loc[0, "advertencias"])
        self.assertIn("96/98", first.loc[0, "advertencias"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new.csv"
            pd.DataFrame([data, customer(RevolvingUtilizationOfUnsecuredLines=0.95)]).to_csv(path, index=False)
            result = predict_csv(path)
        self.assertEqual(result.loc[0, "PD"], first.loc[0, "PD"])
        self.assertEqual(result.loc[0, "decil_riesgo"], first.loc[0, "decil_riesgo"])
        self.assertEqual(result.loc[1, "banda_riesgo"], "Muy Alto")

    @patch("src.predict.load_model_reference", return_value=(FakeModel(), reference()))
    def test_cutoff_ties_are_in_lower_decile(self, _load):
        result = predict_records(customer(RevolvingUtilizationOfUnsecuredLines=0.4))
        self.assertEqual(result.loc[0, "decil_riesgo"], 4)
        self.assertEqual(result.loc[0, "banda_riesgo"], "Bajo")

    def test_bad_inputs_and_stale_reference_fail(self):
        with self.assertRaisesRegex(ValueError, "exactly the expected"):
            predict_records({"age": 20})
        with self.assertRaisesRegex(ValueError, "negative"):
            predict_records(customer(age=-1))
        with self.assertRaisesRegex(ValueError, "numeric"):
            predict_records(customer(age="unknown"))
        with self.assertRaisesRegex(ValueError, "infinite"):
            predict_records(customer(age=float("inf")))
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            ref_path = Path(directory) / "ref.json"
            model_path.write_bytes(b"not a trusted model")
            ref_path.write_text(json.dumps({"version": 1, "model_sha256": "wrong"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_model_reference(model_path, ref_path)

    def test_ks_cdf_and_deciles_with_ties(self):
        y = [0, 0, 1, 1]
        p = [0.1, 0.2, 0.2, 0.9]
        thresholds, good, bad = cumulative_distributions(y, p)
        np.testing.assert_array_equal(thresholds, [0.1, 0.2, 0.9])
        self.assertAlmostEqual(np.max(abs(good - bad)), ks_statistic(y, p))
        rates = decile_rates(y, p, np.arange(1, 10) / 10)
        self.assertEqual(rates.loc[2, "n"], 2)
        self.assertAlmostEqual(rates.loc[2, "tasa_observada"], 0.5)


if __name__ == "__main__":
    unittest.main()
