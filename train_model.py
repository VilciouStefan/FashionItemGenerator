"""Train a lightweight MobileNetV3 classifier and measure held-out accuracy."""
import argparse
import json
import random

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from config import (MANIFEST, PROCESSED, MODELS, MODEL, METRICS,
                    CLASSES, SEED)
from model_utils import make_model, image_transform, get_device


class ClothingDataset(Dataset):
    def __init__(self, records, training=False):
        self.records = records
        self.transform = image_transform(training)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(PROCESSED / record["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, CLASSES.index(record["label"])


def run_epoch(model, loader, device, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Keep frozen BatchNorm statistics unchanged.
    model.features.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train(epochs=5, batch_size=16, force_cpu=False):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    random.seed(SEED)
    torch.manual_seed(SEED)
    if not MANIFEST.exists():
        raise FileNotFoundError("Run preprocess_dataset.py first.")
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    train_rows = [r for r in records if r["split"] == "train"]
    val_rows = [r for r in records if r["split"] == "val"]
    assert train_rows and val_rows
    assert not ({r["image_id"] for r in train_rows} & {r["image_id"] for r in val_rows})
    device = get_device(force_cpu)
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(0), flush=True)
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Training crops: {len(train_rows)} | Validation: {len(val_rows)}")
    loaders = [
        DataLoader(ClothingDataset(rows, training), batch_size=batch_size,
                   shuffle=training, num_workers=0, pin_memory=device.type == "cuda")
        for rows, training in [(train_rows, True), (val_rows, False)]
    ]
    print("Loading pretrained ImageNet weights (internet needed on first run)...", flush=True)
    model = make_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    MODELS.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, loaders[0], device, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, loaders[1], device, loss_fn)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val_loss, "val_accuracy": val_acc})
        print(f"Epoch {epoch}/{epochs}: train loss {train_loss:.4f}, "
              f"train acc {train_acc:.1%}, val loss {val_loss:.4f}, "
              f"val acc {val_acc:.1%}", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({"classes": CLASSES, "state_dict": model.state_dict(),
                        "epoch": epoch, "val_accuracy": val_acc}, MODEL)
    METRICS.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation accuracy: {best:.1%}")
    print("Saved:", MODEL)
    # Automatically classify the catalog using the trained model.
    from build_catalog import build_catalog
    build_catalog(batch_size, force_cpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.cpu)
