"""
src/preprocessing.py — Feature engineering and train/test split

IMPORTANT: SMOTE is applied ONLY to training data, never to the test set.
"""
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from config import config

logger = logging.getLogger(__name__)


def split_features_target(df: pd.DataFrame):
    """Separate features from the target column."""
    X = df[config.FEATURE_COLUMNS].copy()
    y = df[config.TARGET_COLUMN].copy()
    return X, y


def get_train_test_split(X: pd.DataFrame, y: pd.Series):
    """
    Stratified train/test split preserving class proportions.
    SMOTE must NOT be applied before this step.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    logger.info(
        "Split: train=%d (fraud=%d), test=%d (fraud=%d)",
        len(y_train), int(y_train.sum()),
        len(y_test),  int(y_test.sum()),
    )
    return X_train, X_test, y_train, y_test


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on training data only. Never fit on test data."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    logger.info("Scaler fitted on training data (%d samples).", len(X_train))
    return scaler


def apply_smote(X_train: np.ndarray, y_train: np.ndarray):
    """
    Apply SMOTE only to the training set to handle class imbalance.
    NEVER call this with test data — doing so would cause data leakage.
    """
    sm = SMOTE(random_state=config.RANDOM_STATE, sampling_strategy=config.SMOTE_STRATEGY)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    logger.info(
        "SMOTE applied: %d -> %d samples (fraud: %d -> %d)",
        len(y_train), len(y_res),
        int(y_train.sum()), int(y_res.sum()),
    )
    return X_res, y_res


def preprocess_for_prediction(raw_input: dict, scaler: StandardScaler) -> np.ndarray:
    """
    Transform a single prediction input dict into a scaled numpy array.
    Enforces the same column order used during training.
    """
    row = pd.DataFrame([raw_input])
    row = row[config.FEATURE_COLUMNS]   # enforce training column order
    scaled = scaler.transform(row)
    return scaled
