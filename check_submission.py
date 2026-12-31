import os
import sys
import numpy as np

def test_submission():
    print("=" * 60)
    print("Running Submission Verification Checks")
    print("=" * 60)

    # 1. Check required files
    files = ["predict.py", "model.pt", "train.py"]
    for f in files:
        if os.path.exists(f):
            sz = os.path.getsize(f) / (1024 * 1024)
            print(f"[OK] Found {f} ({sz:.2f} MB)")
        else:
            print(f"[FAIL] Missing file: {f}")
            return False

    # 2. Check predict function signature and output type
    try:
        from predict import predict
    except Exception as e:
        print(f"[FAIL] Could not import predict from predict.py: {e}")
        return False

    print("\nTesting predict() with random batch of images...")
    dummy_input = np.random.randint(0, 256, size=(16, 28, 28), dtype=np.uint8)
    try:
        preds = predict(dummy_input)
    except Exception as e:
        print(f"[FAIL] predict() crashed: {e}")
        return False

    if not isinstance(preds, np.ndarray):
        print(f"[FAIL] Output must be np.ndarray, got {type(preds)}")
        return False

    if preds.shape != (16,):
        print(f"[FAIL] Expected shape (16,), got {preds.shape}")
        return False

    if not np.issubdtype(preds.dtype, np.integer):
        print(f"[FAIL] Expected integer array, got {preds.dtype}")
        return False

    if not np.all((preds >= 0) & (preds <= 10)):
        print(f"[FAIL] Predictions out of bound [0, 10]: {preds}")
        return False

    print("[OK] predict() input/output contract satisfied!")
    print(f"Sample predictions: {preds[:8]}...")
    print("=" * 60)
    print("ALL VERIFICATION CHECKS PASSED!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = test_submission()
    sys.exit(0 if success else 1)

