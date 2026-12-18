"""Predict two-year delinquency proxy PDs using the saved calibrated pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections.abc import Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data_loader import FEATURES
from src.features import CreditFeatureTransformer, DELINQUENCY_COLUMNS
from src.modeling import load_raw_split, positive_probability

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "credit_pd_model.joblib"
REFERENCE_PATH = ROOT / "models" / "credit_risk_reference.json"
TRAIN_PATH = ROOT / "data" / "processed" / "credit_train_raw.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_reference(model_path: Path = MODEL_PATH, train_path: Path = TRAIN_PATH) -> dict:
    """Derive fixed score cutoffs and diagnostic thresholds from raw train only."""
    model_path = Path(model_path)
    model = joblib.load(model_path)
    train, _ = load_raw_split(train_path)
    with threadpool_limits(limits=1):
        scores = positive_probability(model, train)
    cutoffs = np.quantile(scores, np.arange(1, 10) / 10)
    if not np.all(np.diff(cutoffs) > 0):
        raise ValueError("Training PD quantiles are tied; ten stable deciles cannot be defined.")
    diagnostic_train = train.copy()
    diagnostic_train.loc[:, DELINQUENCY_COLUMNS] = diagnostic_train[DELINQUENCY_COLUMNS].mask(
        diagnostic_train[DELINQUENCY_COLUMNS].isin([96, 98])
    )
    p99 = diagnostic_train.quantile(0.99)
    if p99.isna().any() or not np.isfinite(p99).all():
        raise ValueError("Cannot derive finite p99 diagnostics for every training feature.")
    return {
        "version": 1,
        "model_sha256": _sha256(model_path),
        "train_sha256": _sha256(Path(train_path)),
        "reference_population": "in-sample calibrated PDs on the Step 2 train split",
        "quantile_method": "numpy linear; ties at cutoffs assigned to the lower decile",
        "pd_decile_cutoffs": cutoffs.tolist(),
        "feature_p99": p99.to_dict(),
    }


def load_model_reference(model_path: Path = MODEL_PATH, reference_path: Path = REFERENCE_PATH):
    """Load a trusted model only when its saved reference matches its file hash."""
    model_path, reference_path = Path(model_path), Path(reference_path)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference.get("version") != 1 or reference.get("model_sha256") != _sha256(model_path):
        raise ValueError("Risk reference does not match the model; regenerate it from training data.")
    cutoffs = np.asarray(reference.get("pd_decile_cutoffs"), dtype=float)
    if cutoffs.shape != (9,) or not np.isfinite(cutoffs).all() or (
        (cutoffs < 0) | (cutoffs > 1)
    ).any() or not (np.diff(cutoffs) > 0).all():
        raise ValueError("Risk reference must contain nine strictly increasing PD cutoffs in [0, 1].")
    p99 = reference.get("feature_p99")
    if not isinstance(p99, dict) or set(p99) != set(FEATURES):
        raise ValueError("Risk reference does not contain all required feature thresholds.")
    if not np.isfinite(np.asarray(list(p99.values()), dtype=float)).all():
        raise ValueError("Risk reference feature thresholds must be finite.")
    return joblib.load(model_path), reference


def predict_records(
    records: Mapping | pd.DataFrame,
    model_path: Path = MODEL_PATH,
    reference_path: Path = REFERENCE_PATH,
) -> pd.DataFrame:
    """Predict for one mapping or a DataFrame with exactly the ten raw fields."""
    if isinstance(records, Mapping):
        frame = pd.DataFrame([records])
    elif isinstance(records, pd.DataFrame):
        frame = records.copy()
    else:
        raise TypeError("records must be a mapping or pandas DataFrame.")
    if frame.empty:
        raise ValueError("At least one customer record is required.")
    frame = CreditFeatureTransformer._validate(frame)
    if (frame < 0).any().any():
        raise ValueError("Raw feature values cannot be negative.")
    model, reference = load_model_reference(model_path, reference_path)
    with threadpool_limits(limits=1):
        pd_values = positive_probability(model, frame)
    deciles = np.searchsorted(reference["pd_decile_cutoffs"], pd_values, side="left") + 1
    bands = np.select(
        [deciles <= 4, deciles <= 7, deciles <= 9],
        ["Bajo", "Medio", "Alto"],
        default="Muy Alto",
    )
    alerts = []
    for _, row in frame.iterrows():
        messages = []
        missing = row.index[row.isna()].tolist()
        if missing:
            messages.append("Valores faltantes (se imputan): " + ", ".join(missing))
        sentinels = [col for col in DELINQUENCY_COLUMNS if row[col] in (96, 98)]
        if sentinels:
            messages.append("Códigos 96/98 en atrasos: " + ", ".join(sentinels))
        outliers = [col for col in FEATURES if pd.notna(row[col]) and row[col] > reference["feature_p99"][col]]
        if outliers:
            messages.append("Por encima del percentil 99 de train: " + ", ".join(outliers))
        if row["age"] == 0:
            messages.append("Edad igual a cero: revisar dato")
        if pd.notna(row["MonthlyIncome"]) and row["MonthlyIncome"] == 0:
            messages.append("Ingreso cero: DebtRatio es ambiguo")
        if pd.isna(row["MonthlyIncome"]):
            messages.append("Ingreso faltante: DebtRatio es ambiguo")
        if row["RevolvingUtilizationOfUnsecuredLines"] > 1:
            messages.append("Utilización de crédito superior al 100 %")
        if row["DebtRatio"] > 1:
            messages.append("DebtRatio superior a 1: revisar interpretación")
        alerts.append("; ".join(messages) if messages else "Sin advertencias")
    result = frame.copy()
    result["PD"] = pd_values
    result["decil_riesgo"] = deciles
    result["banda_riesgo"] = bands
    result["advertencias"] = alerts
    return result


def predict_csv(path: Path, model_path: Path = MODEL_PATH, reference_path: Path = REFERENCE_PATH):
    """Read a CSV containing only raw model inputs and return predictions."""
    return predict_records(pd.read_csv(path), model_path=model_path, reference_path=reference_path)


def main():
    parser = argparse.ArgumentParser(description="PD proxy de morosidad grave en dos años.")
    parser.add_argument("--csv", type=Path, help="CSV con las diez variables crudas")
    parser.add_argument("--output", type=Path, help="CSV de salida nuevo; nunca sobrescribe")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH, help="Referencia de deciles del modelo")
    parser.add_argument("--build-reference", action="store_true", help="Crear referencia train para el modelo actual")
    args = parser.parse_args()
    if args.build_reference:
        if args.csv or args.output:
            parser.error("--build-reference no se combina con --csv ni --output")
        reference = build_reference()
        with args.reference.open("x", encoding="utf-8") as target:
            json.dump(reference, target, indent=2, allow_nan=False)
        print(f"Referencia creada: {args.reference}")
        return
    if args.output and not args.csv:
        parser.error("--output requiere --csv")
    if args.csv:
        result = predict_csv(args.csv, reference_path=args.reference)
    else:
        examples = [
            {"RevolvingUtilizationOfUnsecuredLines": 0.05, "age": 55,
             "NumberOfTime30-59DaysPastDueNotWorse": 0, "DebtRatio": 0.2,
             "MonthlyIncome": 7000, "NumberOfOpenCreditLinesAndLoans": 8,
             "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
             "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1},
            {"RevolvingUtilizationOfUnsecuredLines": 1.1, "age": 35,
             "NumberOfTime30-59DaysPastDueNotWorse": 3, "DebtRatio": 0.8,
             "MonthlyIncome": 2500, "NumberOfOpenCreditLinesAndLoans": 10,
             "NumberOfTimes90DaysLate": 2, "NumberRealEstateLoansOrLines": 0,
             "NumberOfTime60-89DaysPastDueNotWorse": 2, "NumberOfDependents": 2},
        ]
        result = predict_records(pd.DataFrame(examples), reference_path=args.reference)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as output:
            result.to_csv(output, index=False)
        print(f"Predicciones guardadas: {args.output}")
    else:
        print(result[["PD", "decil_riesgo", "banda_riesgo", "advertencias"]].to_string(index=False))


if __name__ == "__main__":
    main()
