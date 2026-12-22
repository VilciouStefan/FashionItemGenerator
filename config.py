"""Common paths and the eight labels used throughout the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / "dataset" / "annotations" / "instances_attributes_train2020.json"
IMAGES = ROOT / "dataset" / "train"
PROCESSED = ROOT / "dataset" / "processed_fashion"
MANIFEST = PROCESSED / "manifest.json"
MODELS = ROOT / "models"
MODEL = MODELS / "fashion_model.pth"
CATALOG = MODELS / "fashion_catalog.json"
METRICS = MODELS / "training_metrics.json"
SEED = 42
IMAGE_SIZE = 224
# Fashionpedia category name -> short display name
CATEGORY_MAP = {
    "shirt, blouse": "Shirt",
    "top, t-shirt, sweatshirt": "Top",
    "sweater": "Sweater",
    "jacket": "Jacket",
    "coat": "Coat",
    "pants": "Pants",
    "shorts": "Shorts",
    "shoe": "Shoes",
}
CLASSES = list(CATEGORY_MAP.values())
