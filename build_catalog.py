"""Run actual model inference on the cropped images and save the predicted labels."""
import argparse
import hashlib
import json
from collections import Counter

import torch
from PIL import Image

from config import MANIFEST, MODEL, CATALOG, PROCESSED, CLASSES
from model_utils import load_model, image_transform, get_device


def model_digest():
    return hashlib.sha256(MODEL.read_bytes()).hexdigest()


def build_catalog(batch_size=16, force_cpu=False):
    if not MODEL.exists() or not MANIFEST.exists():
        raise FileNotFoundError("Run preprocessing and training first.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    device = get_device(force_cpu)
    model = load_model(MODEL, device)
    transform = image_transform()
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    catalog = []
    print("Classifying clothing catalog with MobileNetV3...", flush=True)
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            tensors = []
            for item in batch:
                with Image.open(PROCESSED / item["path"]) as image:
                    tensors.append(transform(image.convert("RGB")))
            probabilities = model(torch.stack(tensors).to(device)).softmax(dim=1)
            scores, indexes = probabilities.max(dim=1)
            for item, score, index in zip(batch, scores.cpu().tolist(), indexes.cpu().tolist()):
                # The recommendation engine uses the prediction, never the annotation label.
                catalog.append({"path": item["path"], "image_id": item["image_id"],
                                "prediction": CLASSES[index], "confidence": score})
    CATALOG.write_text(json.dumps({"model_sha256": model_digest(), "items": catalog},
                                  indent=2), encoding="utf-8")
    print("Predicted categories:", dict(Counter(r["prediction"] for r in catalog)))
    print("Catalog saved:", CATALOG)
    print("Next: python Fashion.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    build_catalog(args.batch_size, args.cpu)
