import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.config import ExpectedLossAssumptions
from src.data_loader import FEATURES, TARGET
from src.features import (
    AMBIGUOUS_DEBT, DEBT, DELINQUENCY_COLUMNS, UTILIZATION,
    CreditFeatureTransformer, split_credit_data,
)


def fixture():
    data = pd.DataFrame(1.0, index=range(6), columns=FEATURES)
    data["MonthlyIncome"] = [100, 200, 300, 400, np.nan, 0]
    data["NumberOfDependents"] = [0, 1, 2, np.nan, 1, 2]
    data[DEBT] = [0.1, 0.3, 0.5, 2.0, 100, 200]
    data[UTILIZATION] = [0.1, 0.2, 0.3, 0.4, 0.5, 5]
    data.loc[0, DELINQUENCY_COLUMNS[0]] = 96
    data.loc[1, DELINQUENCY_COLUMNS[1]] = 98
    return data


class CreditFeatureTests(unittest.TestCase):
    def test_stratified_split_is_disjoint_and_reproducible(self):
        data = pd.concat([fixture()] * 10, ignore_index=True)
        data[TARGET] = [0, 0, 0, 0, 0, 1] * 10
        x_train, x_test, y_train, y_test = split_credit_data(data)
        self.assertEqual(len(x_train), 48)
        self.assertTrue(set(x_train.index).isdisjoint(x_test.index))
        self.assertTrue(x_train.index.equals(y_train.index))
        self.assertTrue(x_test.index.equals(y_test.index))
        self.assertEqual(y_train.sum(), 8)
        self.assertEqual(y_test.sum(), 2)
        self.assertTrue(x_test.equals(split_credit_data(data)[1]))

    def test_flags_imputation_and_disjoint_debt_meanings(self):
        train = fixture()
        transformer = CreditFeatureTransformer(cap_quantile=0.75).fit(train)
        result = transformer.transform(train)
        self.assertFalse(result.isna().any().any())
        self.assertEqual(result.loc[0, "sentinel_delinquency_flag"], 1)
        self.assertEqual(result.loc[1, "sentinel_delinquency_flag"], 1)
        self.assertEqual(result.loc[0, DELINQUENCY_COLUMNS[0]], 1)
        self.assertEqual(result.loc[4, "missing_income_flag"], 1)
        self.assertEqual(result.loc[4, "MonthlyIncome"], 200)
        self.assertEqual(result.loc[3, "missing_dependents_flag"], 1)
        self.assertEqual(result.loc[3, "NumberOfDependents"], 1)
        self.assertEqual(result.loc[3, "debt_ratio_above_one_flag"], 1)
        self.assertEqual(result.loc[4, "ambiguous_debt_above_one_flag"], 1)
        self.assertEqual(result.loc[4, "debt_ratio_above_one_flag"], 0)
        self.assertEqual(result.loc[5, "unreliable_income_flag"], 1)
        self.assertEqual(result.loc[5, "revolving_above_one_flag"], 1)
        self.assertEqual(result.loc[5, "revolving_above_cap_flag"], 1)
        self.assertEqual(result.loc[5, "ambiguous_debt_above_cap_flag"], 1)
        self.assertEqual(result.loc[5, AMBIGUOUS_DEBT], transformer.caps_[AMBIGUOUS_DEBT])

    def test_test_set_cannot_change_training_statistics(self):
        train = fixture()
        transformer = CreditFeatureTransformer(cap_quantile=0.75).fit(train)
        caps, medians = transformer.caps_.copy(), transformer.medians_.copy()
        test = fixture().iloc[[4]].copy()
        test[UTILIZATION] = 1000000
        test[DEBT] = 1000000
        test["NumberOfDependents"] = np.nan
        transformed = transformer.transform(test)
        pd.testing.assert_series_equal(transformer.caps_, caps)
        pd.testing.assert_series_equal(transformer.medians_, medians)
        self.assertEqual(transformed.iloc[0][UTILIZATION], caps[UTILIZATION])
        self.assertEqual(transformed.iloc[0][AMBIGUOUS_DEBT], caps[AMBIGUOUS_DEBT])
        self.assertEqual(transformed.iloc[0]["NumberOfDependents"], medians["NumberOfDependents"])
        self.assertFalse(transformed.isna().any().any())

    def test_pipeline_clone_and_schema_failures(self):
        pipe = Pipeline([("features", CreditFeatureTransformer())])
        output = clone(pipe).fit_transform(fixture())
        self.assertListEqual(list(output.columns), list(pipe.fit(fixture()).get_feature_names_out()))
        with self.assertRaisesRegex(ValueError, "exactly the expected"):
            pipe.fit(fixture().assign(SeriousDlqin2yrs=0))
        invalid = fixture()
        invalid.loc[0, "age"] = np.inf
        with self.assertRaisesRegex(ValueError, "infinite"):
            pipe.fit(invalid)
        with self.assertRaisesRegex(ValueError, "observed values"):
            pipe.fit(fixture().assign(MonthlyIncome=100))

    def test_assumptions_reject_invalid_values(self):
        for ead, lgd in [(-1, .4), (float("nan"), .4), (1, 1.1), (1, -0.1)]:
            with self.subTest(ead=ead, lgd=lgd), self.assertRaises(ValueError):
                ExpectedLossAssumptions(ead=ead, lgd=lgd)


if __name__ == "__main__":
    unittest.main()
