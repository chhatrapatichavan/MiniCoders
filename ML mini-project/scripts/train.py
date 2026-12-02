from src.train_models import train_all_models


if __name__ == "__main__":
    print("Starting fraud detection model training...")
    result = train_all_models()
    print(f"Training complete. Best model by F1: {result['best_model']}")
