"""
src/prediction.py — Single and batch prediction services
"""
import os
import uuid
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from config import config
from src.preprocessing import preprocess_for_prediction

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def _model_path(model_name: str) -> str:
    fname = config.MODEL_FILES.get(model_name)
    if not fname:
        raise ValueError(f"Unknown model name: '{model_name}'. "
                         f"Valid names: {list(config.MODEL_FILES.keys())}")
    return os.path.join(config.MODELS_DIR, fname)


def load_model(model_name: str):
    """Load a trained model from disk."""
    path = _model_path(model_name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Model artifact not found: {path}.\n"
            "Please train the models first: python scripts/train.py"
        )
    return joblib.load(path)


def load_scaler():
    """Load the fitted StandardScaler from disk."""
    path = os.path.join(config.MODELS_DIR, config.SCALER_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Scaler not found: {path}.\n"
            "Please train the models first: python scripts/train.py"
        )
    return joblib.load(path)


def available_models() -> list:
    """Return names of models whose artifacts exist on disk."""
    return [
        name for name, fname in config.MODEL_FILES.items()
        if os.path.isfile(os.path.join(config.MODELS_DIR, fname))
    ]


def load_metadata() -> dict:
    """Load model training metadata. Returns empty dict if not found."""
    path = os.path.join(config.MODELS_DIR, config.METADATA_FILE)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Single-transaction prediction
# ---------------------------------------------------------------------------

def predict_single(feature_dict: dict, model_name: str = "random_forest") -> dict:
    """
    Predict fraud for a single transaction.

    Parameters
    ----------
    feature_dict : dict — feature column names mapped to numeric values
    model_name   : str  — must be a key in config.MODEL_FILES

    Returns
    -------
    dict with prediction result and metadata

    NOTE: Predictions come from the trained ML model, never from hardcoded rules.
    """
    scaler = load_scaler()
    model  = load_model(model_name)

    # Apply the same preprocessing as during training
    X = preprocess_for_prediction(feature_dict, scaler)

    pred_class = int(model.predict(X)[0])

    # Fraud probability (if available)
    fraud_prob = None
    if hasattr(model, "predict_proba"):
        fraud_prob = round(float(model.predict_proba(X)[0][1]), 6)
    elif hasattr(model, "decision_function"):
        raw = float(model.decision_function(X)[0])
        fraud_prob = round(1 / (1 + (2.718281828 ** -raw)), 6)  # sigmoid

    ref_id    = str(uuid.uuid4())[:8].upper()
    timestamp = datetime.utcnow().isoformat()
    amount    = feature_dict.get("Amount")

    result = {
        "reference_id":      ref_id,
        "timestamp":         timestamp,
        "model_name":        model_name,
        "predicted_class":   pred_class,
        "is_fraud":          pred_class == 1,
        "fraud_probability": fraud_prob,
        "amount":            amount,
        "status":            "POTENTIALLY FRAUDULENT" if pred_class == 1 else "LIKELY LEGITIMATE",
    }
    logger.info("Single prediction: ref=%s  class=%d  prob=%s", ref_id, pred_class, fraud_prob)
    return result


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------

def predict_batch(df: pd.DataFrame, model_name: str = "random_forest") -> pd.DataFrame:
    """
    Predict fraud for all rows in a DataFrame.

    Parameters
    ----------
    df         : pd.DataFrame — must contain all columns in config.FEATURE_COLUMNS
    model_name : str

    Returns
    -------
    DataFrame with original columns plus Predicted_Class, Prediction_Label,
    and Fraud_Probability (when available).
    """
    # Drop target column if accidentally present
    if config.TARGET_COLUMN in df.columns:
        df = df.drop(columns=[config.TARGET_COLUMN])

    # Validate required columns
    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required feature columns: {missing}")

    scaler = load_scaler()
    model  = load_model(model_name)

    X = df[config.FEATURE_COLUMNS].copy()

    # Validate numeric
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isnull().any().any():
        bad_cols = X.columns[X.isnull().any()].tolist()
        raise ValueError(f"Non-numeric or missing values in columns: {bad_cols}")
    if np.isinf(X.values).any():
        raise ValueError("Uploaded CSV contains infinite values.")

    X_scaled = scaler.transform(X)
    preds    = model.predict(X_scaled)

    results = df.copy()
    results["Predicted_Class"]   = preds
    results["Prediction_Label"]  = ["Fraud" if p == 1 else "Legitimate" for p in preds]

    if hasattr(model, "predict_proba"):
        fraud_probs = model.predict_proba(X_scaled)[:, 1]
        results["Fraud_Probability"] = np.round(fraud_probs, 6)

    return results
