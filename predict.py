import os
from pathlib import Path
import numpy as np
import torch
from model import build_model
import config

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        model_dir = Path(os.path.dirname(__file__))
        weights_path = model_dir / "model.pt"
        if not weights_path.exists():
            weights_path = model_dir / "outputs" / "best_model.pt"
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights file not found in {model_dir}")

        ckpt = torch.load(weights_path, map_location=_DEVICE, weights_only=False)
        model = build_model(num_classes=ckpt.get("num_classes", config.NUM_CLASSES), in_channels=1)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.to(_DEVICE).eval()
        _MODEL = model
    return _MODEL

def predict(images: np.ndarray) -> np.ndarray:
    """
    Required interface by the competition:
    - images: uint8 array, shape (N, 28, 28), values 0-255
    - return: int array, shape (N,), values 0-10

    Applies Test-Time Augmentation (TTA) with original + horizontally flipped views
    for enhanced generalization and higher macro-F1 on unseen test data.
    """
    if images.ndim == 2:
        images = np.expand_dims(images, 0)

    # Tensor in [-1, 1]
    tensor = torch.from_numpy(images.copy()).unsqueeze(1).float() / 255.0
    tensor = (tensor - 0.5) / 0.5
    tensor = tensor.to(_DEVICE)

    model = _get_model()
    batch_size = 256
    preds = []
    with torch.no_grad():
        for i in range(0, len(tensor), batch_size):
            batch = tensor[i : i + batch_size]
            # Normal forward
            logits_orig = model(batch)
            # TTA horizontal flip
            logits_flip = model(torch.flip(batch, dims=[3]))
            # Ensemble average probabilities
            probs = (torch.softmax(logits_orig, dim=1) + torch.softmax(logits_flip, dim=1)) / 2.0
            p = probs.argmax(dim=1).cpu().numpy()
            preds.append(p)

    return np.concatenate(preds).astype(int)

if __name__ == "__main__":
    import gzip, struct
    print("Testing predict() interface with TTA on validation set...")
    val_path = config.DATA_DIR / "valid-images-idx3-ubyte.gz"
    val_lbl_path = config.DATA_DIR / "valid-labels-idx1-ubyte.gz"

    if val_path.exists() and val_lbl_path.exists():
        with gzip.open(val_path, "rb") as f:
            f.read(4)
            shape = struct.unpack(">3I", f.read(12))
            xva = np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)
        with gzip.open(val_lbl_path, "rb") as f:
            f.read(4)
            shape = struct.unpack(">1I", f.read(4))
            yva = np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)

        y_pred = predict(xva)
        print("Predictions shape:", y_pred.shape, "Dtype:", y_pred.dtype)
        print("Unique predicted labels:", np.unique(y_pred))
        acc = (y_pred == yva).mean()
        print(f"Validation Accuracy: {acc * 100:.2f}%")
