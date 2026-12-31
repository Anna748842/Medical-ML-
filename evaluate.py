import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
import config
from dataset import load_idx
from predict import predict

def main():
    valid_img_path = config.DATA_DIR / "valid-images-idx3-ubyte.gz"
    valid_lbl_path = config.DATA_DIR / "valid-labels-idx1-ubyte.gz"

    if not valid_img_path.exists() or not valid_lbl_path.exists():
        raise FileNotFoundError(f"Validation dataset files missing in {config.DATA_DIR}")

    print("Loading validation dataset...")
    xva = load_idx(valid_img_path)
    yva = load_idx(valid_lbl_path)

    print(f"Running predictions on {len(xva)} validation images via predict() interface...")
    y_pred = predict(xva)

    acc = (y_pred == yva).mean()
    print("=" * 65)
    print(f"OVERALL VALIDATION ACCURACY: {acc * 100:.2f}%")
    print("=" * 65)
    print("Classification Report:")
    target_names = [f"Class {i}" for i in range(config.NUM_CLASSES)]
    print(classification_report(yva, y_pred, target_names=target_names, digits=4, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(yva, y_pred))

if __name__ == "__main__":
    main()
