import gzip
import struct
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T
import config

def load_idx(path: str | Path) -> np.ndarray:
    """Read an MNIST/IDX .gz file into a numpy array."""
    with gzip.open(path, "rb") as f:
        _, _, dtype, ndim = struct.unpack(">BBBB", f.read(4))
        shape = struct.unpack(f">{ndim}I", f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)
        return data.copy()

class MedicalMNISTDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray | None = None, transform=None):
        # images: (N, 28, 28) uint8
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Expand grayscale channel (1, 28, 28)
        img = torch.from_numpy(self.images[idx]).unsqueeze(0).float() / 255.0
        # Normalize to [-1, 1]
        img = (img - 0.5) / 0.5

        if self.transform:
            img = self.transform(img)

        if self.labels is not None:
            label = int(self.labels[idx])
            return img, label
        return img

def get_train_transforms():
    return torch.nn.Sequential(
        T.RandomCrop(size=(28, 28), padding=2, padding_mode="edge"),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
    )

def make_idx_loaders():
    train_img_path = config.DATA_DIR / "train-images-idx3-ubyte.gz"
    train_lbl_path = config.DATA_DIR / "train-labels-idx1-ubyte.gz"
    valid_img_path = config.DATA_DIR / "valid-images-idx3-ubyte.gz"
    valid_lbl_path = config.DATA_DIR / "valid-labels-idx1-ubyte.gz"

    if not train_img_path.exists():
        raise FileNotFoundError(f"Missing training data file: {train_img_path}")

    xtr = load_idx(train_img_path)
    ytr = load_idx(train_lbl_path)
    xva = load_idx(valid_img_path)
    yva = load_idx(valid_lbl_path)

    train_ds = MedicalMNISTDataset(xtr, ytr, transform=get_train_transforms())
    valid_ds = MedicalMNISTDataset(xva, yva, transform=None)

    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )
    return train_loader, valid_loader, ytr, yva
