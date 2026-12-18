"""Reproduce the selected model's development-set risk diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.modeling import load_raw_split, model_searches, positive_probability, risk_metrics
from src.predict import MODEL_PATH, REFERENCE_PATH, ROOT, load_model_reference

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TRAIN = ROOT / "data" / "processed" / "credit_train_raw.csv"
TEST = ROOT / "data" / "processed" / "credit_test_raw.csv"
METRICS = REPORTS / "03_model_metrics.json"


def cumulative_distributions(y, probabilities):
    """Return empirical score CDFs for good and bad customers, including ties."""
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Both classes and aligned one-dimensional inputs are required.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    thresholds = np.unique(p)
    goods = np.sort(p[y == 0])
    bads = np.sort(p[y == 1])
    good_cdf = np.searchsorted(goods, thresholds, side="right") / len(goods)
    bad_cdf = np.searchsorted(bads, thresholds, side="right") / len(bads)
    return thresholds, good_cdf, bad_cdf


def decile_rates(y, probabilities, cutoffs):
    """Use the same fixed train-based deciles as inference, not test ranks."""
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    cumulative_distributions(y, p)
    cutoffs = np.asarray(cutoffs, dtype=float)
    if cutoffs.shape != (9,) or not np.isfinite(cutoffs).all() or not (np.diff(cutoffs) > 0).all():
        raise ValueError("Nine strictly increasing decile cutoffs are required.")
    groups = np.searchsorted(cutoffs, p, side="left") + 1
    result = pd.DataFrame({"decil": groups, "evento": y, "pd": p})
    return result.groupby("decil").agg(
        n=("evento", "size"), tasa_observada=("evento", "mean"), pd_media=("pd", "mean")
    ).reindex(range(1, 11))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_plots(reference_path: Path = REFERENCE_PATH):
    """Fit the previously selected logistic baseline and generate five plots."""
    metadata = json.loads(METRICS.read_text(encoding="utf-8"))
    if metadata["selection"]["winner"] != "hist_gradient_boosting":
        raise ValueError("The saved comparison does not select HistGradientBoosting.")
    calibration = metadata["calibration"]
    if calibration != {"method": "sigmoid", "folds": 5, "random_state": 123, "ensemble": False}:
        raise ValueError("Unsupported calibration metadata; inspect the saved configuration.")
    boosted, reference = load_model_reference(MODEL_PATH, reference_path)
    if boosted.method != "sigmoid" or boosted.ensemble is not False or len(boosted.calibrated_classifiers_) != 1:
        raise ValueError("Expected the saved five-fold sigmoid model with ensemble=False.")
    uncalibrated = boosted.calibrated_classifiers_[0].estimator
    X_train, y_train = load_raw_split(TRAIN)
    X_test, y_test = load_raw_split(TEST)
    if len(X_train) != 120_000 or len(X_test) != 30_000 or not X_train.index.intersection(X_test.index).empty:
        raise ValueError("Unexpected or overlapping train/test splits.")

    logistic = model_searches(None)["logistic"].estimator.set_params(
        **metadata["selection"]["best_parameters"]["logistic"]
    )
    logistic_calibrated = CalibratedClassifierCV(
        estimator=logistic, method="sigmoid", ensemble=False, n_jobs=1,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=123),
    )
    with threadpool_limits(limits=1):
        logistic_calibrated.fit(X_train, y_train)
        p_logistic = positive_probability(logistic_calibrated, X_test)
        p_boosted = positive_probability(boosted, X_test)
        p_before = positive_probability(uncalibrated, X_test)

    for name, probabilities in [("logistic", p_logistic), ("hist_gradient_boosting", p_boosted)]:
        actual = risk_metrics(y_test, probabilities)
        expected = metadata["test_metrics_calibrated"][name]
        if any(not np.isclose(actual[key], expected[key], rtol=1e-5, atol=1e-7) for key in actual):
            raise ValueError(f"{name} metrics differ from Step 3; check model, data and versions.")

    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, p in [("HistGradientBoosting", p_boosted), ("Regresión logística", p_logistic)]:
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {risk_metrics(y_test, p)['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Azar")
    ax.set(title="Curvas ROC: evaluación de desarrollo", xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
    ax.legend()
    _save(fig, FIGURES / "05_curva_roc.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, p in [("HistGradientBoosting", p_boosted), ("Regresión logística", p_logistic)]:
        precision, recall, _ = precision_recall_curve(y_test, p)
        ax.plot(recall, precision, label=f"{label} (AP = {average_precision_score(y_test, p):.3f})")
    ax.axhline(y_test.mean(), color="gray", linestyle="--", label=f"Tasa base test = {y_test.mean():.2%}")
    ax.set(title="Precisión y sensibilidad: evaluación de desarrollo", xlabel="Sensibilidad (recall)", ylabel="Precisión")
    ax.legend()
    _save(fig, FIGURES / "06_precision_recall.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, p in [("Antes de sigmoid", p_before), ("Después de sigmoid", p_boosted)]:
        observed, predicted = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibración ideal")
    ax.set(title="Calibración del modelo ganador: 10 cuantiles", xlabel="PD media predicha", ylabel="Tasa de morosidad observada")
    ax.legend()
    _save(fig, FIGURES / "07_calibracion_sigmoid.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    thresholds, good_cdf, bad_cdf = cumulative_distributions(y_test, p_boosted)
    best = int(np.argmax(np.abs(good_cdf - bad_cdf)))
    ax.plot(thresholds, good_cdf, label="Buenos pagadores")
    ax.plot(thresholds, bad_cdf, label="Morosos")
    ax.vlines(thresholds[best], good_cdf[best], bad_cdf[best], color="black", linestyle="--",
              label=f"KS = {abs(good_cdf[best] - bad_cdf[best]):.3f}")
    ax.set(title="KS: distribuciones acumuladas de PD", xlabel="Umbral de PD", ylabel="Proporción acumulada")
    ax.legend()
    _save(fig, FIGURES / "08_ks_acumuladas.png")

    rates = decile_rates(y_test, p_boosted, reference["pd_decile_cutoffs"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rates.index, rates["tasa_observada"] * 100, marker="o", label="Morosidad observada")
    ax.plot(rates.index, rates["pd_media"] * 100, marker="o", label="PD media predicha")
    ax.set(title="Morosidad observada y PD por decil de referencia", xlabel="Decil definido en train", ylabel="Tasa (%)", xticks=range(1, 11))
    ax.legend()
    _save(fig, FIGURES / "09_default_vs_pd_por_decil.png")
    return rates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generar diagnósticos de desarrollo del modelo guardado.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()
    table = generate_plots(reference_path=args.reference)
    print(table.to_string())
    print(f"\nCinco figuras guardadas en {FIGURES}")
