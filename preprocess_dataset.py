"""Extract a balanced subset of clothing crops, without loading the giant JSON into RAM."""
import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import ijson
from PIL import Image, ImageOps

from config import (ANNOTATIONS, IMAGES, PROCESSED, MANIFEST, CATEGORY_MAP,
                    CLASSES, IMAGE_SIZE, SEED)


def read_items(key):
    with ANNOTATIONS.open("rb") as file:
        yield from ijson.items(file, f"{key}.item", use_float=True)


def split_for(image_id):
    # All crops from the same original photograph go in the same split.
    digest = hashlib.sha256(f"{SEED}:{image_id}".encode()).digest()
    return "val" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def crop_item(path, bbox, output):
    with Image.open(path) as original:
        image = original.convert("RGB")
        x, y, w, h = bbox
        left, top = max(0, math.floor(x)), max(0, math.floor(y))
        right = min(image.width, math.ceil(x + w))
        bottom = min(image.height, math.ceil(y + h))
        if right - left < 40 or bottom - top < 40:
            return False
        crop = image.crop((left, top, right, bottom))
        # Letterbox rather than stretch the garment.
        crop = ImageOps.pad(crop, (IMAGE_SIZE, IMAGE_SIZE),
                            method=Image.Resampling.LANCZOS, color=(235, 235, 235))
        output.parent.mkdir(parents=True, exist_ok=True)
        crop.save(output, quality=90)
        return True


def preprocess(per_class=100):
    if not 10 <= per_class <= 100:
        raise ValueError("Choose 10–100 examples per category.")
    if not ANNOTATIONS.is_file() or not IMAGES.is_dir():
        raise FileNotFoundError(f"Expected:\n{ANNOTATIONS}\n{IMAGES}")

    print("Reading category names...", flush=True)
    ids = {int(c["id"]): CATEGORY_MAP[c["name"].strip().lower()]
           for c in read_items("categories")
           if c["name"].strip().lower() in CATEGORY_MAP}
    missing = set(CLASSES) - set(ids.values())
    if missing:
        raise ValueError(f"Missing Fashionpedia categories: {missing}")

    print("Reading image filenames...", flush=True)
    filenames = {int(im["id"]): im["file_name"] for im in read_items("images")}

    print("Reading bounding boxes (may take a few minutes)...", flush=True)
    candidates = defaultdict(list)
    for ann in read_items("annotations"):
        label = ids.get(int(ann["category_id"]))
        image_id = int(ann["image_id"])
        bbox = ann.get("bbox", [])
        if (label and image_id in filenames and not ann.get("iscrowd", 0)
                and len(bbox) == 4 and min(bbox[2:]) >= 40):
            candidates[split_for(image_id), label].append(
                (image_id, int(ann["id"]), tuple(map(float, bbox))))

    rng = random.Random(SEED)
    val_count = max(2, round(per_class * 0.2))
    limits = {"train": per_class - val_count, "val": val_count}
    records = []
    for split, limit in limits.items():
        for label in CLASSES:
            pool = candidates[split, label]
            rng.shuffle(pool)
            seen_images = set()
            count = 0
            for image_id, annotation_id, bbox in pool:
                if image_id in seen_images:
                    continue
                source = IMAGES / filenames[image_id]
                relative = Path(split) / label / f"{annotation_id}.jpg"
                try:
                    if not crop_item(source, bbox, PROCESSED / relative):
                        continue
                except (OSError, ValueError):
                    continue
                records.append({"path": relative.as_posix(), "label": label,
                                "split": split, "image_id": image_id,
                                "annotation_id": annotation_id})
                seen_images.add(image_id)
                count += 1
                if count >= limit:
                    break
            print(f"{split:5s} {label:8s}: {count}/{limit}", flush=True)
            if count == 0:
                raise RuntimeError(f"No valid {label} images in {split}. Check dataset/train.")
    train_ids = {r["image_id"] for r in records if r["split"] == "train"}
    val_ids = {r["image_id"] for r in records if r["split"] == "val"}
    assert not train_ids & val_ids, "Data leakage!"
    assert len(records) <= 800
    PROCESSED.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2), encoding="utf-8")
    temporary.replace(MANIFEST)
    print(f"Done: {len(records)} crops; {len(train_ids)} train source images, "
          f"{len(val_ids)} validation source images.")
    print("Manifest:", MANIFEST)
    print("Next: python train_model.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=100)
    preprocess(parser.parse_args().per_class)
