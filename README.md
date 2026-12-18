# Credit Risk & Expected Loss Decision Engine

An end-to-end credit-risk portfolio project that estimates a two-year proxy for probability of default (PD) and explores illustrative expected loss. It combines reproducible data ingestion, model development, calibrated inference, and an interactive Streamlit interface.

- **What:** Estimate severe delinquency risk and explore `EL = PD × EAD × LGD`.
- **Problem:** A 6.684% event rate, missing or ambiguous financial data, and potentially miscalibrated scores from class weighting.
- **Solution:** Fold-fitted preprocessing, stratified model comparison, out-of-fold sigmoid calibration, SHA-256-linked inference, and a Streamlit app.
- **Tech stack:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit, and Jupyter.

## Key Results & Calibration Impact

Metrics below are for **calibrated models on the 30,000-row development test set**. HistGradientBoosting was selected using training cross-validation, before test evaluation.

| Model | ROC-AUC | Gini | Average Precision | KS | Brier |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **0.8681** | **0.7363** | **0.4082** | **0.5783** | **0.0487** |
| Logistic Regression | 0.8618 | 0.7236 | 0.3928 | 0.5688 | 0.0504 |

The selected balanced Logistic Regression had an **uncalibrated Brier score of approximately 0.1445 in training CV** and a **calibrated score of 0.0504 on the development test**. These are different samples and fitting procedures, so they are not a paired comparison. On the same development test, its Brier score changed from **0.1438 before sigmoid calibration to 0.0504 after calibration**. This improvement does not establish calibration on a new population.

> **Development test, not blind holdout:** the earlier EDA examined all 150,000 rows. Independent external or temporal validation is needed before drawing production conclusions.

## Visual Diagnostics

**EDA:** class imbalance, observed risk drivers, and financial feature distributions.

![Default proxy distribution](reports/figures/01_default_rate_distribution.png)

![Bad rate by risk drivers](reports/figures/02_bad_rate_by_risk_drivers.png)

![Financial feature distributions](reports/figures/03_financial_features_distributions.png)

**Model evaluation:** development-set discrimination, calibration, and risk segmentation.

![Model diagnostics overview](reports/figures/04_pd_model_diagnostics.png)

![ROC comparison](reports/figures/05_curva_roc.png)

![Precision-recall comparison](reports/figures/06_precision_recall.png)

![Calibration before and after sigmoid](reports/figures/07_calibracion_sigmoid.png)

![KS cumulative distributions](reports/figures/08_ks_acumuladas.png)

![Observed delinquency and mean PD by decile](reports/figures/09_default_vs_pd_por_decil.png)

## Interactive Demo & Quickstart

The Streamlit app accepts raw customer features, provides fictional examples and input warnings, and lets users vary illustrative EAD and LGD. Do not enter real personal data.

**1. Set up Python 3.12 and download the public dataset** (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data_loader
```

**2. Run notebooks 01–03 in order**, executing all cells in each. Open each command separately:

```powershell
jupyter notebook notebooks\01_eda_credit_risk.ipynb
jupyter notebook notebooks\02_feature_engineering.ipynb
jupyter notebook notebooks\03_modeling_and_evaluation.ipynb
```

The notebooks produce the raw train/test splits and the trained, calibrated model. Raw data, generated splits, serialized models, and the default risk reference are excluded from Git; they must be generated locally.

**3. Build the reference once, then run inference and the app:**

```powershell
python -m src.predict --build-reference
python -m src.predict
python -m src.predict --csv customers.csv --output predictions.csv
python -m src.evaluate_plots
python -m unittest discover -s tests -v
streamlit run app/streamlit_app.py
```

The CSV must contain exactly the ten raw feature columns listed in `src/data_loader.py`. `src.predict` also exposes `predict_records()` for a dictionary or DataFrame. The reference builder and CSV output do not overwrite existing files. If the model changes, preserve or move the old default reference and rebuild it; a hash mismatch is rejected. An alternate reference can be created with `--build-reference --reference models\another_reference.json` and passed to the prediction and plot scripts with `--reference`; the app uses the default reference.

## Project Structure

```text
.streamlit/config.toml           Streamlit light theme
app/streamlit_app.py             Interactive portfolio demo
data/raw/                        Original OpenML download
data/processed/                  Generated raw splits and split metadata
models/                          Generated model and risk reference
notebooks/
  01_eda_credit_risk.ipynb       Financial EDA
  02_feature_engineering.ipynb   Train/test split and feature engineering
  03_modeling_and_evaluation.ipynb  Model selection and evaluation
reports/
  figures/                       EDA and PD evaluation figures
  03_*.csv, 03_model_metrics.json  Model metrics and analyses
src/
  data_loader.py                 Download and dataset integrity checks
  features.py                    Split and train-fitted feature transformer
  config.py                      Illustrative EAD/LGD assumptions
  modeling.py                    Model selection, calibration, and metrics
  predict.py                     Validated inference and fixed risk bands
  evaluate_plots.py              Reproducible development diagnostics
  preprocessing.py, train.py     Reserved modules
tests/                           Loader, feature, model, inference, and app tests
requirements.txt                 Python dependencies
```

## Methodology & Engineering Rigor

- **Dataset:** [Give Me Some Credit, OpenML ID 45577, version 1](https://www.openml.org/d/45577), training partition: **150,000 rows**, **10,026 events**, and a **6.684% event rate**. The public download requires no Kaggle credentials; the loader verifies OpenML's published MD5 (`53fbc48b682ecfac16697dfea4cb3c39`).
- **Target:** `SeriousDlqin2yrs` identifies **90+ days past due within two years**. It is a proxy for default, not necessarily regulatory default or an annual PD.
- **Split and leakage control:** An 80/20 stratified split with `random_state=42` yields 120,000 train and 30,000 development-test rows. Imputation, caps, and scaling are fitted within each training fold; test is not used to fit them.
- **Missingness and sentinels:** `MonthlyIncome` is missing in **29,731 rows (19.82%)**. Income and dependents missingness are flagged before train-median imputation. Delinquency values **96/98** are flagged before replacement and imputation; their meaning is not assumed.
- **Financial extremes:** Ratios are capped using training-fold 99th percentiles, with indicators preserving threshold crossings. When income is missing or non-positive, `DebtRatio` is isolated as `ambiguous_debt_value`; it is not asserted to be an absolute debt amount.
- **Modeling:** Five-fold `StratifiedKFold` compares Logistic Regression, with and without balanced class weights, against HistGradientBoosting. Selection uses mean training-CV ROC-AUC; sigmoid calibration uses out-of-fold training predictions. CV is not nested.
- **Inference:** A SHA-256-linked reference fixes decile cutoffs from **in-sample training PDs**, not each prediction batch. Illustrative bands are Low (1–4), Medium (5–7), High (8–9), and Very High (10). The predictor validates inputs and reports missing values and outliers.

## Limitations & Disclaimers

- **No real credit decisions:** this is a portfolio and development tool, not a validated underwriting system or regulatory model. Do not use it to approve or reject applicants.
- **Non-blind test and non-nested selection:** full-dataset EDA preceded the split, and hyperparameters and model families were selected using the same CV folds. Development metrics can be optimistic; an independent external or temporal test is required.
- **Illustrative loss assumptions:** the dataset does not contain EAD or LGD. `src/config.py` uses **EAD = 10,000 monetary units** and **LGD = 45%** as an example, not measured or calibrated business inputs. Expected loss is an illustration, not observed loss.
- **In-sample deciles:** cutoffs may reflect overfitting and are not validated policy thresholds. Test groups based on fixed train cutoffs need not have equal sizes or match the test-ranked deciles in notebook 03.
- **Data and interpretation:** missingness is not proven MNAR; outliers and 96/98 codes require investigation. Associations, permutation importance, and approximate interventional SHAP are not causal. Limited SHAP sampling and dependent features can produce unrealistic combinations.
- **Reproducibility and safety:** dependency versions are not pinned; record compatible versions for exact environment reproduction. Load `joblib` files only from trusted sources. The dataset's historical vintage, representativeness, and monetary units require assessment before extrapolation.

---
**Author:** Angel Espinoza Reyes
