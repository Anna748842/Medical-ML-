# Medical-ML Image Classification

Medical-ML is a PyTorch image classification project for 28 x 28 grayscale medical images. It trains a compact convolutional model to predict one of 11 classes, reports validation accuracy and macro-averaged F1, and exposes a submission-style `predict(images)` interface.

The model uses a ConvNeXt-inspired architecture with residual blocks and squeeze-and-excitation attention. Training includes class-balanced loss weighting, label smoothing, random crops/flips/rotation, Mixup/CutMix, AdamW, and cosine learning-rate decay.

## Results

The included `model.pt` was trained for 100 epochs and achieved the best validation result at epoch 84:

| Metric | Result |
| --- | ---: |
| Validation accuracy | **92.27%** |
| Validation macro-averaged F1 | **87.74%** |
| Validation samples | 2,354 |
| Model checkpoint size | **4.07 MB** |

The metrics are reported from `outputs/history.json` and describe validation performance only. They are not a guarantee of test-set or real-world performance.

## Project Features

- 28 x 28 grayscale image classification with 11 labels (0-10)
- Compact custom PyTorch model in `model.py`
- IDX/MNIST-format dataset loading in `dataset.py`
- Class-weighted training with macro-F1 optimization
- Data augmentation and Mixup/CutMix regularization
- Checkpoint selection by validation macro-F1
- Test-time augmentation in `predict.py`
- Submission interface and verification script
- Validation evaluation and confusion matrix reporting

## Repository Structure

```text
Medical-ML/
|-- dataset/                  # IDX/MNIST training and validation data
|-- outputs/
|   |-- best_model.pt         # Best checkpoint
|   |-- history.json          # Per-epoch training history
|   |-- predictions.csv       # Generated prediction output
|   `-- class_names.json      # Saved class names
|-- config.py                 # Paths, data shape, and training settings
|-- dataset.py                # IDX reader and PyTorch data loaders
|-- model.py                  # Model architecture
|-- train.py                  # Training loop
|-- evaluate.py               # Validation evaluation
|-- predict.py                # Required prediction interface
|-- check_submission.py       # Submission smoke test
|-- model.pt                  # Submission model weights
`-- requirements.txt           # Python dependencies
```

## Requirements

- Python 3.9 or later
- PyTorch
- torchvision
- NumPy
- Pillow
- scikit-learn
- pandas
- matplotlib
- tqdm

For GPU training, install a PyTorch build that supports the CUDA version available on your machine.

## Installation

Clone or download the repository, enter it, and install the dependencies:

```bash
cd Medical-ML
python -m pip install -r requirements.txt
```

It is recommended to use a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset

The training and validation files must remain in `dataset/` in IDX/MNIST gzip format:

```text
dataset/
|-- train-images-idx3-ubyte.gz
|-- train-labels-idx1-ubyte.gz
|-- valid-images-idx3-ubyte.gz
`-- valid-labels-idx1-ubyte.gz
```

The expected dataset shape is:

- Training images: 13,375 grayscale images
- Validation images: 2,354 grayscale images
- Image shape: `(28, 28)` or `(N, 28, 28)`
- Pixel range: integers from 0 to 255
- Labels: integers from 0 to 10

The loader in `dataset.py` converts images to normalized tensors and provides augmentation for training.

## Training

Start training with:

```bash
python train.py
```

The default settings in `config.py` use 100 epochs, batch size 128, AdamW, and a cosine learning-rate schedule. Training automatically:

1. Loads the IDX dataset.
2. Computes inverse-frequency class weights.
3. Trains the model on the training split.
4. Evaluates macro-F1 and accuracy on the validation split.
5. Saves the best checkpoint to `outputs/best_model.pt`.
6. Copies the best checkpoint to `model.pt`.
7. Writes epoch metrics to `outputs/history.json`.

Use a GPU for faster training. CPU training is supported, but is generally slower.

## Evaluation

Evaluate the saved model on the validation set:

```bash
python evaluate.py
```

This prints overall validation accuracy, a per-class classification report, and a confusion matrix.

## Prediction Interface

`predict.py` provides the expected callable interface:

```python
import numpy as np
from predict import predict

images = np.zeros((8, 28, 28), dtype=np.uint8)
predictions = predict(images)

print(predictions.shape)  # (8,)
print(predictions.dtype)  # integer dtype
```

The input must be a NumPy array containing 28 x 28 grayscale images. The output is a one-dimensional integer NumPy array with one label from 0 to 10 per image. The loader applies test-time horizontal-flip augmentation and averages probabilities before choosing the final class.

Run the interface smoke test with:

```bash
python check_submission.py
```

This checks that the required files exist and verifies that `predict()` accepts a random batch and returns correctly shaped integer predictions.

## Submission Contents

For a submission, include at minimum:

- `predict.py`
- `model.pt`
- `train.py`

Keep `model.pt` in the same directory as `predict.py`, because `predict.py` searches relative to its own location. Also retain the model architecture in `model.py` or include it in the submission as required by the evaluator.

## Notes and Limitations

- Validation metrics depend on the supplied dataset split and may not predict performance on unseen data.
- The model expects exactly 28 x 28 grayscale images.
- `model.pt` is an 11-class checkpoint; labels must remain within the 0-10 range.
- `predict.py` loads the model once on the first call and reuses it for later calls.
- Training and validation outputs are generated locally and may differ if the dataset, environment, or random state changes.
