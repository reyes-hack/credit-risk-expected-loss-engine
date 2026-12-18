"""Train-only credit feature engineering for the OpenML 45577 schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from src.data_loader import FEATURES, TARGET

DELINQUENCY_COLUMNS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
UTILIZATION = "RevolvingUtilizationOfUnsecuredLines"
DEBT = "DebtRatio"
AMBIGUOUS_DEBT = "ambiguous_debt_value"
FLAGS = [
    "sentinel_delinquency_flag",
    "missing_income_flag",
    "missing_dependents_flag",
    "unreliable_income_flag",
    "debt_ratio_above_one_flag",
    "ambiguous_debt_above_one_flag",
    "revolving_above_one_flag",
    "debt_ratio_above_cap_flag",
    "ambiguous_debt_above_cap_flag",
    "revolving_above_cap_flag",
]


def split_credit_data(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split raw predictors and target before fitting any transformations."""
    if TARGET not in data.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes and no missing values.")
    if not data.index.is_unique:
        raise ValueError("Input index must uniquely identify each source row.")
    return train_test_split(
        data[FEATURES], data[TARGET], test_size=test_size,
        random_state=random_state, stratify=data[TARGET],
    )


class CreditFeatureTransformer(TransformerMixin, BaseEstimator):
    """Preserve risk flags, cap ratios on train only, and impute train medians."""

    def __init__(self, cap_quantile: float = 0.99):
        self.cap_quantile = cap_quantile

    @staticmethod
    def _validate(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame with the raw feature names.")
        if not X.columns.is_unique or set(X.columns) != set(FEATURES):
            raise ValueError("X must contain exactly the expected raw features, without the target.")
        try:
            result = X.loc[:, FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError("All raw features must be numeric.") from exc
        if np.isinf(result.to_numpy()).any():
            raise ValueError("Raw features must not contain infinite values.")
        return result

    @staticmethod
    def _engineer(X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        sentinel = result[DELINQUENCY_COLUMNS].isin([96, 98])
        result["sentinel_delinquency_flag"] = sentinel.any(axis=1).astype(int)
        result.loc[:, DELINQUENCY_COLUMNS] = result[DELINQUENCY_COLUMNS].mask(sentinel)
        result["missing_income_flag"] = result["MonthlyIncome"].isna().astype(int)
        result["missing_dependents_flag"] = result["NumberOfDependents"].isna().astype(int)
        unreliable = result["MonthlyIncome"].isna() | result["MonthlyIncome"].le(0)
        result["unreliable_income_flag"] = unreliable.astype(int)
        result["debt_ratio_above_one_flag"] = (result[DEBT].gt(1) & ~unreliable).astype(int)
        result["ambiguous_debt_above_one_flag"] = (result[DEBT].gt(1) & unreliable).astype(int)
        result["revolving_above_one_flag"] = result[UTILIZATION].gt(1).astype(int)
        # Ambiguous values are not known to be absolute debt; isolate their scale.
        result[AMBIGUOUS_DEBT] = result[DEBT].where(unreliable)
        result[DEBT] = result[DEBT].where(~unreliable)
        return result

    def fit(self, X: pd.DataFrame, y=None):
        if not 0 < self.cap_quantile <= 1:
            raise ValueError("cap_quantile must be in (0, 1].")
        raw = self._validate(X)
        if raw.empty:
            raise ValueError("Cannot fit on an empty training set.")
        data = self._engineer(raw)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        self.caps_ = data[[DEBT, AMBIGUOUS_DEBT, UTILIZATION]].quantile(self.cap_quantile)
        if self.caps_.isna().any():
            raise ValueError("Training data must include observed values for all three capped variables.")
        capped = self._cap(data)
        numeric_cols = [*FEATURES, AMBIGUOUS_DEBT]
        self.medians_ = capped[numeric_cols].median()
        if self.medians_.isna().any():
            raise ValueError("Training data must include an observed value for every numeric feature.")
        return self

    def _cap(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        for column, flag in [
            (DEBT, "debt_ratio_above_cap_flag"),
            (AMBIGUOUS_DEBT, "ambiguous_debt_above_cap_flag"),
            (UTILIZATION, "revolving_above_cap_flag"),
        ]:
            result[flag] = result[column].gt(self.caps_[column]).astype(int)
            result[column] = result[column].clip(upper=self.caps_[column])
        return result

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["caps_", "medians_"])
        data = self._cap(self._engineer(self._validate(X)))
        data.loc[:, self.medians_.index] = data.loc[:, self.medians_.index].fillna(self.medians_)
        return data.loc[:, self.get_feature_names_out()]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, ["caps_", "medians_"])
        if input_features is not None and list(input_features) != FEATURES:
            raise ValueError("input_features must match the fitted feature names.")
        return np.asarray([*FEATURES, AMBIGUOUS_DEBT, *FLAGS], dtype=object)
