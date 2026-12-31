# Medical Image Classification Challenge (28x28 Grayscale, 11 Classes)

Complete PyTorch solution optimized for **Macro-averaged F1** score on 11-class 28x28 medical images with model size tie-breaker advantages.

---

## 1. Challenge Overview & Submission Requirements

- **Task**: Assign each 28x28 grayscale image to one of 11 classes (labeled 0–10).
- **Primary Metric**: **Macro-averaged F1** across all 11 classes (every class counts equally regardless of size).
- **Tie-breaker**: Higher accuracy and **smaller model size**.
- **Data Format**: IDX/MNIST format (`.gz` files):
  - `data/train-images-idx3-ubyte.gz` (13,375 images)
  - `data/train-labels-idx1-ubyte.gz` (13,375 labels)
  - `data/valid-images-idx3-ubyte.gz` (2,354 images)
  - `data/valid-labels-idx1-ubyte.gz` (2,354 labels)
- **Submission Requirements**:
  1. `predict.py` with interface:
     ```python
     def predict(images: np.ndarray) -> np.ndarray:
         # images: uint8 array, shape (N, 28, 28), values 0-255
         # return: int array, shape (N,), values 0-10
     ```
  2. Model weights file: `model.pt` loaded from the same directory using `os.path.dirname(__file__)`.
  3. Training code: `train.py`.
  4. Only submit the final model, no extra intermediate checkpoints.

---

## 2. Architecture & Competition Optimizations

1. **Custom `MedicalResNet`**:
   - Designed specifically for 28x28 grayscale medical scans (no severe early downsampling like standard ImageNet models).
   - Residual connections with **Squeeze-and-Excitation (SE)** attention modules to calibrate channel-wise feature dependencies.
   - Low parameter footprint (~700k parameters / ~2.8MB checkpoint) giving maximum advantage on the model-size tie-breaker.
2. **Imbalance-Aware Loss**:
   - Class frequencies range from 595 (Class 5) to 3,327 (Class 10).
   - `CrossEntropyLoss` is weighted with inverse class frequencies and label smoothing (`0.05`) to directly optimize Macro-F1.
3. **Data Augmentations**:
   - Random edge-padding crops (`size=28, padding=2`), horizontal flips (`p=0.5`), and small rotations (`degrees=10`).
4. **Learning Rate Schedule**:
   - `CosineAnnealingWarmRestarts` with `AdamW` (`lr=1e-3, weight_decay=1e-4`).

---

## 3. Quickstart Commands

### Verify Submission Interface
Before submitting or after training, run the self-check tool:
```bash
python check_submission.py
```

### Train (100 Epochs)
```bash
python train.py
```
*Note: In Google Colab or on a GPU machine, 100 epochs will complete in approximately 5–7 minutes.*

### Evaluate On Validation Set
```bash
python evaluate.py
```

---

## 4. Google Colab Instructions (GPU Accelerated)

1. Set Colab runtime: **Runtime > Change runtime type > T4 GPU**.
2. Mount Google Drive or upload this folder:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/Medical-ML
   ```
3. Run training:
   ```bash
   !python train.py
   ```
4. Verify package before deadline:
   ```bash
   !python check_submission.py
   ```
5. Zip the team submission folder:
   ```bash
   !zip -r team_submission.zip predict.py model.pt train.py
   ```
