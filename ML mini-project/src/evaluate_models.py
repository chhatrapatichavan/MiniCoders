"""
src/evaluate_models.py — Evaluation metrics and reporting

All evaluation is performed on the original, untouched test set.
Metrics are computed from actual model predictions — not hardcoded.
"""
import os
import json
import logging
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from config import config

logger = logging.getLogger(__name__)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> dict:
    """
    Evaluate a trained model on the (untouched) test set.
    Returns a dict of all relevant metrics and confusion matrix values.

    NOTE: y_test is the original stratified split — never SMOTE-augmented.
    """
    y_pred = model.predict(X_test)

    # Probability/score for ROC-AUC and PR-AUC
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(X_test)
        # Normalise to [0,1] using sigmoid for display
        y_prob = 1 / (1 + np.exp(-raw))
    else:
        y_prob = y_pred.astype(float)

    # Core metrics
    acc  = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec  = float(recall_score(y_test, y_pred, zero_division=0))
    f1   = float(f1_score(y_test, y_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_test, y_prob))
    except Exception:
        roc_auc = 0.0

    try:
        avg_prec = float(average_precision_score(y_test, y_prob))
    except Exception:
        avg_prec = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0

    # Full classification report
    report = classification_report(
        y_test, y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0,
    )
    logger.info("Classification report for %s:\n%s", model_name, report)

    return {
        "model_name":            model_name,
        "accuracy":              round(acc, 6),
        "precision":             round(prec, 6),
        "recall":                round(rec, 6),
        "f1":                    round(f1, 6),
        "roc_auc":               round(roc_auc, 6),
        "avg_precision":         round(avg_prec, 6),
        "true_positives":        int(tp),
        "true_negatives":        int(tn),
        "false_positives":       int(fp),
        "false_negatives":       int(fn),
        "confusion_matrix":      cm.tolist(),
        "classification_report": report,
    }


def load_model_results() -> dict:
    """
    Load previously saved model evaluation results from disk.
    Returns empty dict if file is missing (models not yet trained).
    """
    results_path = os.path.join(config.MODELS_DIR, config.RESULTS_FILE)
    if not os.path.isfile(results_path):
        return {}
    with open(results_path, "r") as f:
        return json.load(f)


def models_trained() -> bool:
    """Return True only if all model artifacts and the scaler exist on disk."""
    required = list(config.MODEL_FILES.values()) + [
        config.SCALER_FILE,
        config.METADATA_FILE,
    ]
    for fname in required:
        if not os.path.isfile(os.path.join(config.MODELS_DIR, fname)):
            return False
    return True
