"""
src/data_loader.py — Dataset loading and validation utilities
"""
import os
import logging

import numpy as np
import pandas as pd
from config import config

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = config.FEATURE_COLUMNS + [config.TARGET_COLUMN]


def dataset_exists() -> bool:
    """Return True if the dataset CSV is present on disk."""
    return os.path.isfile(config.DATASET_PATH)


def load_dataset() -> pd.DataFrame:
    """
    Load creditcard.csv from the data/ directory.
    Raises FileNotFoundError with a helpful message when absent.
    """
    if not dataset_exists():
        raise FileNotFoundError(
            f"Dataset not found at '{config.DATASET_PATH}'.\n"
            "Please download creditcard.csv from:\n"
            "  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place it inside the 'data/' directory."
        )
    logger.info("Loading dataset from %s", config.DATASET_PATH)
    df = pd.read_csv(config.DATASET_PATH)
    logger.info("Dataset loaded: %d rows, %d columns", *df.shape)
    return df


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate the dataframe and return a summary dict.
    Raises ValueError on critical problems.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if config.TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{config.TARGET_COLUMN}' is missing.")

    valid_classes = set(df[config.TARGET_COLUMN].unique())
    if not valid_classes.issubset({0, 1}):
        raise ValueError(
            f"Target column contains unexpected values: {valid_classes}. Expected {{0, 1}}."
        )

    total        = len(df)
    fraud_count  = int(df[config.TARGET_COLUMN].sum())
    legit_count  = total - fraud_count
    fraud_pct    = round(fraud_count / total * 100, 4) if total else 0
    missing_vals = int(df.isnull().sum().sum())
    duplicates   = int(df.duplicated().sum())

    summary = {
        "total_transactions": total,
        "fraud_count":        fraud_count,
        "legit_count":        legit_count,
        "fraud_percentage":   fraud_pct,
        "missing_values":     missing_vals,
        "duplicate_records":  duplicates,
        "columns":            list(df.columns),
        "shape":              list(df.shape),
    }
    logger.info("Dataset validation passed: %s", summary)
    return summary


def generate_synthetic_dataset_if_missing() -> str:
    """Create a compact synthetic fraud dataset if the real Kaggle CSV is absent."""
    if dataset_exists():
        return config.DATASET_PATH

    os.makedirs(config.DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    n_rows = 5000

    time_col = rng.uniform(0, 86400, size=n_rows)
    feature_matrix = [time_col]
    for i in range(1, 29):
        feature_matrix.append(rng.normal(0, 1.5, size=n_rows))
    amount_col = rng.lognormal(mean=3.0, sigma=1.0, size=n_rows)
    feature_matrix.append(amount_col)

    df = pd.DataFrame(np.column_stack(feature_matrix), columns=config.FEATURE_COLUMNS)

    fraud_mask = rng.random(n_rows) < 0.02
    if fraud_mask.any():
        df.loc[fraud_mask, "Amount"] = rng.lognormal(mean=4.5, sigma=0.9, size=int(fraud_mask.sum()))
        for col in [f"V{i}" for i in range(1, 29)]:
            df.loc[fraud_mask, col] = df.loc[fraud_mask, col] + rng.normal(3.0, 1.2, size=int(fraud_mask.sum()))

    df[config.TARGET_COLUMN] = 0
    df.loc[fraud_mask, config.TARGET_COLUMN] = 1
    df = df.round(6)
    df.to_csv(config.DATASET_PATH, index=False)
    logger.info("Generated synthetic dataset with %d rows at %s", len(df), config.DATASET_PATH)
    return config.DATASET_PATH


def get_dataset_summary() -> dict:
    """
    Load dataset and return summary. Returns error dict when unavailable.
    """
    try:
        generate_synthetic_dataset_if_missing()
        df = load_dataset()
        summary = validate_dataset(df)
        summary["available"] = True
        return summary
    except Exception as exc:  # noqa: BLE001
        logger.error("Dataset summary error: %s", exc)
        return {"available": False, "message": str(exc)}
