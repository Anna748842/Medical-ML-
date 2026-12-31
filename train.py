import json, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

import config
from dataset import make_idx_loaders
from model import build_model

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

def cutmix_or_mixup(images, labels, alpha_mixup=0.2, alpha_cutmix=1.0, prob=0.4):
    """Mixup / CutMix regularizer to prevent overfitting and boost generalization."""
    if random.random() > prob:
        return images, labels, None, 1.0

    r = random.random()
    batch_size = images.size(0)
    indices = torch.randperm(batch_size, device=images.device)

    if r < 0.5:
        # Mixup
        lam = np.random.beta(alpha_mixup, alpha_mixup)
        mixed_x = lam * images + (1 - lam) * images[indices]
        return mixed_x, labels, labels[indices], lam
    else:
        # CutMix
        lam = np.random.beta(alpha_cutmix, alpha_cutmix)
        _, _, h, w = images.shape
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)

        cx = np.random.randint(w)
        cy = np.random.randint(h)

        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)

        mixed_x = images.clone()
        mixed_x[:, :, bby1:bby2, bbx1:bbx2] = images[indices, :, bby1:bby2, bbx1:bbx2]
        lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (h * w))
        return mixed_x, labels, labels[indices], lam

def run_epoch(model, loader, criterion, optimizer, scaler, device, training=True):
    model.train(training)
    total_loss = 0.0
    all_y, all_pred = [], []
    amp_enabled = device.type == "cuda"

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in tqdm(loader, leave=False):
            images, labels = batch
            images = images.to(device, non_blocking=amp_enabled)
            labels = labels.to(device, non_blocking=amp_enabled)

            if training:
                optimizer.zero_grad(set_to_none=True)
                images, targets_a, targets_b, lam = cutmix_or_mixup(images, labels, prob=0.3)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
                if training and targets_b is not None:
                    loss = lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)
                else:
                    loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_y.extend(labels.detach().cpu().tolist())
            all_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_y, all_pred)
    macro_f1 = f1_score(all_y, all_pred, average="macro", zero_division=0)
    return avg_loss, acc, macro_f1

def main():
    seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print(f"Training on: {device} | Epochs: {config.EPOCHS} | Batch: {config.BATCH_SIZE}")
    print("=" * 65)

    train_loader, val_loader, ytr, yva = make_idx_loaders()
    print(f"Train samples: {len(train_loader.dataset)} | Valid samples: {len(val_loader.dataset)}")

    # Class weighting to maximize Macro-F1 across all 11 classes
    classes, counts = np.unique(ytr, return_counts=True)
    total_samples = len(ytr)
    # Smoothed inverse class frequency: (total / (N * count)) ** 0.5
    raw_weights = total_samples / (len(classes) * counts.astype(np.float32))
    class_weights = np.power(raw_weights, 0.5)
    class_weights /= class_weights.mean()
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = build_model(num_classes=config.NUM_CLASSES, in_channels=config.IN_CHANNELS).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=config.LABEL_SMOOTHING)

    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_macro_f1 = 0.0
    best_acc = 0.0
    history = []

    for epoch in range(1, config.EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, training=True
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, training=False
        )
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc, "train_f1": train_f1,
            "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"]
        })

        is_best = val_f1 > best_macro_f1
        if is_best:
            best_macro_f1 = val_f1
            best_acc = val_acc
            payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "num_classes": config.NUM_CLASSES,
                "val_macro_f1": val_f1,
                "val_acc": val_acc
            }
            torch.save(payload, config.OUTPUT_DIR / "best_model.pt")
            torch.save(payload, config.ROOT / "model.pt")

        flag = " [BEST]" if is_best else ""
        print(
            f"Epoch {epoch:03d}/{config.EPOCHS} | "
            f"Train: loss {train_loss:.4f}, acc {train_acc*100:.2f}%, f1 {train_f1:.4f} | "
            f"Val: loss {val_loss:.4f}, acc {val_acc*100:.2f}%, f1 {val_f1:.4f} | "
            f"{time.time() - t0:.1f}s{flag}"
        )

    with open(config.OUTPUT_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("=" * 65)
    print(f"Training completed! Best Validation Macro F1: {best_macro_f1:.4f} | Accuracy: {best_acc*100:.2f}%")
    print(f"Saved submission model weights to: model.pt and {config.OUTPUT_DIR / 'best_model.pt'}")

if __name__ == "__main__":
    main()
