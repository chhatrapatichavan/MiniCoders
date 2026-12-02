import os

from config import config
from src.data_loader import generate_synthetic_dataset_if_missing
from src.train_models import train_all_models


def test_generate_synthetic_dataset_if_missing():
    if os.path.exists(config.DATASET_PATH):
        os.remove(config.DATASET_PATH)

    path = generate_synthetic_dataset_if_missing()

    assert os.path.exists(path)
    assert path == config.DATASET_PATH


def test_train_all_models_succeeds():
    result = train_all_models()

    assert "best_model" in result
    assert result["best_model"] in config.MODEL_FILES
    assert os.path.exists(os.path.join(config.MODELS_DIR, config.RESULTS_FILE))
