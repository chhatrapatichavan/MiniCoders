"""
config.py — Application configuration
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class Config:
    # Paths
    DATA_DIR        = os.path.join(BASE_DIR, "data")
    MODELS_DIR      = os.path.join(BASE_DIR, "models")
    DATABASE_PATH   = os.path.join(BASE_DIR, "fraud_detection.db")
    DATASET_PATH    = os.path.join(DATA_DIR, "creditcard.csv")

    # Upload settings
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024   # 50 MB
    ALLOWED_EXTENSIONS = {"csv"}
    UPLOAD_FOLDER      = os.path.join(BASE_DIR, "data", "uploads")

    # Model settings
    RANDOM_STATE    = 42
    TEST_SIZE       = 0.20
    SMOTE_STRATEGY  = "minority"

    # Flask
    SECRET_KEY      = os.environ.get("SECRET_KEY", "cc_fraud_detection_secret_2024")
    DEBUG           = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    # Features expected by the model (30 columns, no Class)
    FEATURE_COLUMNS = (
        ["Time"] +
        [f"V{i}" for i in range(1, 29)] +
        ["Amount"]
    )
    TARGET_COLUMN   = "Class"

    # Model file names
    MODEL_FILES = {
        "logistic_regression": "logistic_regression.pkl",
        "decision_tree":       "decision_tree.pkl",
        "random_forest":       "random_forest.pkl",
    }
    SCALER_FILE      = "scaler.pkl"
    METADATA_FILE    = "model_metadata.json"
    RESULTS_FILE     = "model_results.json"

config = Config()
