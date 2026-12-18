"""Model selection, probability diagnostics, and illustrative credit-risk analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    make_scorer,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ExpectedLossAssumptions
from src.data_loader import FEATURES, TARGET
from src.features import CreditFeatureTransformer


def load_raw_split(path):
    """Load one Step 2 split, preserving row identities and excluding the target."""
    data = pd.read_csv(path, index_col="source_row")
    if not data.index.is_unique:
        raise ValueError(f"Duplicated source row identifiers in {path}.")
    if not data.columns.is_unique or set(data.columns) != set(FEATURES + [TARGET]):
        raise ValueError(f"Unexpected columns in {path}.")
    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError(f"Both binary target classes are required in {path}.")
    return data.loc[:, FEATURES], data[TARGET].astype(int)


def _validate_binary(y_true, probabilities):
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("Targets and probabilities must be nonempty aligned 1-D arrays.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary target classes are required.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    return y, p


def ks_statistic(y_true, probabilities):
    y, p = _validate_binary(y_true, probabilities)
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(np.abs(tpr - fpr)))


def risk_metrics(y_true, probabilities):
    """Metrics for a positive class of serious delinquency."""
    y, p = _validate_binary(y_true, probabilities)
    auc = roc_auc_score(y, p)
    return {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "average_precision": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
    }


def positive_probability(estimator, X):
    """Locate class 1 explicitly and reject invalid model outputs."""
    classes = np.asarray(estimator.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1 or len(classes) != 2:
        raise ValueError("Estimator must expose exactly two classes including class 1.")
    values = np.asarray(estimator.predict_proba(X), dtype=float)
    if values.ndim != 2 or values.shape != (len(X), 2):
        raise ValueError("Estimator returned a probability matrix with an unexpected shape.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Estimator returned invalid probabilities.")
    if not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Estimator probability rows must sum to one.")
    return values[:, positive[0]]


def model_searches(cv):
    """Small, explicit grids; preprocessing is re-fitted inside every CV fold."""
    models = {
        "logistic": (
            Pipeline([
                ("features", CreditFeatureTransformer()),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            {"model__C": [0.1, 1.0], "model__class_weight": [None, "balanced"]},
        ),
        "hist_gradient_boosting": (
            Pipeline([
                ("features", CreditFeatureTransformer()),
                ("model", HistGradientBoostingClassifier(
                    max_iter=150, learning_rate=0.05, l2_regularization=1.0,
                    early_stopping=False, random_state=42,
                )),
            ]),
            {"model__max_leaf_nodes": [15, 31]},
        ),
    }
    scorers = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "ks": make_scorer(ks_statistic, response_method="predict_proba"),
        "neg_brier": "neg_brier_score",
    }
    return {
        name: GridSearchCV(
            pipeline, grid, scoring=scorers, refit="roc_auc", cv=cv,
            n_jobs=1, error_score="raise", return_train_score=False,
        )
        for name, (pipeline, grid) in models.items()
    }


def fit_candidates(X_train, y_train):
    """Tune exclusively on train and choose by mean fold ROC-AUC before test."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    searches = model_searches(cv)
    rows = []
    for name, search in searches.items():
        search.fit(X_train, y_train)
        i = search.best_index_
        results = search.cv_results_
        auc = float(results["mean_test_roc_auc"][i])
        rows.append({
            "model": name,
            "roc_auc": auc,
            "roc_auc_std": float(results["std_test_roc_auc"][i]),
            "gini": 2 * auc - 1,
            "average_precision": float(results["mean_test_average_precision"][i]),
            "ks": float(results["mean_test_ks"][i]),
            "brier": -float(results["mean_test_neg_brier"][i]),
            "best_params": search.best_params_,
        })
    comparison = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)
    winner = comparison.index[0]
    return searches, comparison, winner


def calibrate_candidates(searches, X_train, y_train):
    """Sigmoid calibration from train-only out-of-fold predictions, one model per family."""
    calibrated = {}
    for name, search in searches.items():
        calibration_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
        model = CalibratedClassifierCV(
            estimator=search.best_estimator_, method="sigmoid", cv=calibration_cv,
            ensemble=False, n_jobs=1,
        )
        calibrated[name] = model.fit(X_train, y_train)
    return calibrated


def economic_deciles(y_true, probabilities, assumptions: ExpectedLossAssumptions):
    """Rank-based deciles; ties may split across adjacent buckets."""
    y, p = _validate_binary(y_true, probabilities)
    if len(y) < 10:
        raise ValueError("At least ten observations are required for deciles.")
    order = np.argsort(p, kind="stable")
    buckets = np.empty(len(p), dtype=int)
    for decile, indices in enumerate(np.array_split(order, 10), start=1):
        buckets[indices] = decile
    data = pd.DataFrame({"decile": buckets, "pd": p, "event": y})
    result = data.groupby("decile").agg(
        n=("event", "size"), observed_bad_rate=("event", "mean"),
        mean_pd=("pd", "mean"), pd_min=("pd", "min"), pd_max=("pd", "max"),
    )
    result["assumed_ead"] = result["n"] * assumptions.ead
    result["illustrative_el"] = result["mean_pd"] * result["assumed_ead"] * assumptions.lgd
    return result


def importance_on_sample(estimator, X, y, random_state=42):
    """Permutation importance on raw input variables, measured by AUC."""
    result = permutation_importance(
        estimator, X, y, scoring="roc_auc", n_repeats=3,
        random_state=random_state, n_jobs=1,
    )
    return pd.DataFrame({
        "feature": X.columns,
        "auc_drop_mean": result.importances_mean,
        "auc_drop_std": result.importances_std,
    }).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)


def approximate_shap(estimator, X, background, n_permutations=16, random_state=42):
    """Approximate interventional Shapley values on raw inputs and output probabilities."""
    if not isinstance(X, pd.DataFrame) or not isinstance(background, pd.DataFrame):
        raise TypeError("X and background must be DataFrames.")
    if X.empty or background.empty or not X.columns.is_unique or not X.columns.equals(background.columns):
        raise ValueError("Nonempty X and background must share the same unique columns.")
    if not isinstance(n_permutations, int) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer.")
    rng = np.random.default_rng(random_state)
    observed = X.reset_index(drop=True)
    values = np.zeros((len(X), len(X.columns)), dtype=float)
    baseline = np.zeros(len(X), dtype=float)
    for _ in range(n_permutations):
        indices = rng.integers(0, len(background), size=len(X))
        current = background.iloc[indices].reset_index(drop=True).copy()
        previous = positive_probability(estimator, current)
        baseline += previous
        for column_index in rng.permutation(len(X.columns)):
            name = X.columns[column_index]
            current[name] = observed[name]
            updated = positive_probability(estimator, current)
            values[:, column_index] += updated - previous
            previous = updated
    values /= n_permutations
    baseline /= n_permutations
    summary = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_shap": values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return summary, values, baseline


def plot_diagnostics(y, probabilities, output_dir):
    """Save ROC, PR, reliability and KS plots for each final calibrated candidate."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for name, p in probabilities.items():
        y_checked, p = _validate_binary(y, p)
        fpr, tpr, thresholds = roc_curve(y_checked, p)
        precision, recall, _ = precision_recall_curve(y_checked, p)
        observed, predicted = calibration_curve(y_checked, p, n_bins=10, strategy="quantile")
        separation = np.abs(tpr - fpr)
        ks_index = int(np.argmax(separation))
        axes[0, 0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_checked, p):.3f})")
        axes[0, 1].plot(recall, precision, label=f"{name} (AP {average_precision_score(y_checked, p):.3f})")
        axes[1, 0].plot(predicted, observed, marker="o", label=name)
        finite = np.isfinite(thresholds)
        axes[1, 1].plot(thresholds[finite], separation[finite], label=f"{name} (KS {separation[ks_index]:.3f})")
    axes[0, 0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0, 0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[0, 1].axhline(np.mean(y), linestyle="--", color="gray", label="Tasa base")
    axes[0, 1].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall")
    axes[1, 0].plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    axes[1, 0].set(xlabel="PD media estimada", ylabel="Tasa observada", title="Calibración (10 cuantiles)")
    axes[1, 1].set(xlabel="Umbral de PD", ylabel="|TPR − FPR|", title="Separación KS por umbral")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle("Evaluación de desarrollo: candidatos calibrados", fontsize=15)
    fig.tight_layout()
    path = output_dir / "04_pd_model_diagnostics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
