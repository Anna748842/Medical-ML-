from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_CLASSES = 11
IMAGE_SIZE = 28
IN_CHANNELS = 1

# Training hyperparameters
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
PATIENCE = 15
NUM_WORKERS = 0  # 0 is safe across all platforms (Windows multiprocessing safe)
SEED = 42
