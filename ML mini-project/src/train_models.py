"""
src/train_models.py — Model training pipeline

Pipeline:
  1. Load and validate dataset
  2. Stratified train/test split
  3. Fit StandardScaler on training data only
  4. Apply SMOTE to training data only (never test)
  5. Train each model on SMOTE-balanced training data
  6. Evaluate every model on the original untouched test set
  7. Save all artifacts + metadata

Model selection uses F1-Score, not accuracy alone.
"""
import os
import json
import logging
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from config import config
from src.data_loader import generate_synthetic_dataset_if_missing, load_dataset, validate_dataset
from src.preprocessing import (
    split_features_target,
    get_train_test_split,
    fit_scaler,
    apply_smote,
)
from src.evaluate_models import evaluate_model

logger = logging.getLogger(__name__)


def _get_models() -> dict:
    """Define the three classifiers to train."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            solver="lbfgs",
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            max_depth=10,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def ensure_project_ready() -> dict:
    """Guarantee the dataset exists and the models have been trained."""
    generate_synthetic_dataset_if_missing()

    required = list(config.MODEL_FILES.values()) + [
        config.SCALER_FILE,
        config.METADATA_FILE,
        config.RESULTS_FILE,
    ]
    missing_required = [
        fname for fname in required if not os.path.isfile(os.path.join(config.MODELS_DIR, fname))
    ]
    if missing_required:
        logger.info("Missing model artifacts; training project defaults now: %s", missing_required)
        return train_all_models()

    return {"results": {}, "best_model": "random_forest", "metadata": {}}


def train_all_models() -> dict:
    """
    Execute the full training and evaluation pipeline.
    Returns a results dictionary with metrics for all models.
    """
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    generate_synthetic_dataset_if_missing()

    # ---- Step 1: Load & validate ----
    logger.info("Loading dataset...")
    df = load_dataset()
    validate_dataset(df)

    # ---- Step 2: Split features / target ----
    X, y = split_features_target(df)

    # ---- Step 3: Stratified train/test split ----
    X_train, X_test, y_train, y_test = get_train_test_split(X, y)

    # ---- Step 4: Fit scaler on TRAINING data only ----
    scaler = fit_scaler(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled  = scaler.transform(X_test)   # transform only, never fit

    # ---- Step 5: Apply SMOTE to TRAINING data only ----
    # SMOTE must NEVER be applied to test data (would cause data leakage).
    X_train_res, y_train_res = apply_smote(X_train_scaled, y_train.values)

    # ---- Step 6: Train and evaluate each model ----
    models      = _get_models()
    all_results = {}

    for model_name, model in models.items():
        logger.info("Training %s ...", model_name)
        model.fit(X_train_res, y_train_res)

        # Evaluate on the ORIGINAL, untouched test set
        metrics = evaluate_model(model, X_test_scaled, y_test.values, model_name)
        all_results[model_name] = metrics
        logger.info(
            "%s — Accuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f  ROC-AUC=%.4f",
            model_name,
            metrics["accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1"], metrics["roc_auc"],
        )

        # Save model artifact
        model_path = os.path.join(config.MODELS_DIR, config.MODEL_FILES[model_name])
        joblib.dump(model, model_path)
        logger.info("Saved %s → %s", model_name, model_path)

    # ---- Step 7: Save scaler ----
    scaler_path = os.path.join(config.MODELS_DIR, config.SCALER_FILE)
    joblib.dump(scaler, scaler_path)
    logger.info("Scaler saved → %s", scaler_path)

    # ---- Step 8: Save metadata ----
    metadata = {
        "feature_columns": config.FEATURE_COLUMNS,
        "target_column":   config.TARGET_COLUMN,
        "random_state":    config.RANDOM_STATE,
        "test_size":       config.TEST_SIZE,
        "smote_strategy":  config.SMOTE_STRATEGY,
        "models_trained":  list(models.keys()),
        "train_samples":   int(len(y_train_res)),
        "test_samples":    int(len(y_test)),
    }
    meta_path = os.path.join(config.MODELS_DIR, config.METADATA_FILE)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # ---- Step 9: Save results ----
    results_path = os.path.join(config.MODELS_DIR, config.RESULTS_FILE)
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # ---- Best model by F1 (not accuracy) ----
    best_model_name = max(all_results, key=lambda k: all_results[k]["f1"])
    logger.info("Best model by F1-Score: %s (F1=%.4f)", best_model_name, all_results[best_model_name]["f1"])

    return {
        "results":     all_results,
        "best_model":  best_model_name,
        "metadata":    metadata,
    }
