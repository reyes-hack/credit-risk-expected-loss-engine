"""Download and load the fixed OpenML Give Me Some Credit training dataset."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

import pandas as pd
import requests
from scipy.io import arff

DATASET_ID = 45577
DATASET_URL = "https://openml.org/data/v1/download/22116561/Give-Me-Some-Credit.arff"
DATASET_MD5 = "53fbc48b682ecfac16697dfea4cb3c39"
DATASET_NAME = "give_me_some_credit_45577.arff"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
TARGET = "SeriousDlqin2yrs"
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def _md5(path: Path) -> str:
    digest = hashlib.md5()  # OpenML publishes this checksum for integrity.
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_data(raw_dir: Path = RAW_DIR) -> Path:
    """Fetch the public ARFF once; reject a corrupt or unexpected cached file."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / DATASET_NAME
    if destination.exists():
        if _md5(destination) != DATASET_MD5:
            raise ValueError(f"Cached dataset checksum does not match OpenML: {destination}")
        return destination

    temporary_path = None
    try:
        with requests.get(DATASET_URL, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=raw_dir, suffix=".download", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        temporary.write(chunk)
        if _md5(temporary_path) != DATASET_MD5:
            raise ValueError("Downloaded dataset checksum does not match OpenML.")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def load_data(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load unmodified observations and validate the expected schema and labels."""
    path = download_data(raw_dir)
    records, _ = arff.loadarff(path)
    frame = pd.DataFrame(records)
    expected = [TARGET, *FEATURES]
    if frame.columns.tolist() != expected:
        raise ValueError(f"Unexpected dataset columns: {frame.columns.tolist()}")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise")
    if len(frame) != 150_000 or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Unexpected dataset size or non-binary target.")
    return frame


if __name__ == "__main__":
    data = load_data()
    print(f"OpenML {DATASET_ID}: {len(data):,} rows; proxy default rate: {data[TARGET].mean():.3%}")
