"""Small rule-based recommendation layer using neural-network predictions."""
import hashlib
import json
import random

from config import CATALOG, MODEL, PROCESSED

STYLES = ("Casual", "Elegant", "Streetwear", "Sport")
SEASONS = ("Spring", "Summer", "Autumn", "Winter")

# Fashionpedia has no complete style/season labels. These are explicit
# category preferences, not AI predictions of style, fabric or weather suitability.
STYLE_TOP = {
    "Casual": {"Top": 4, "Shirt": 2, "Sweater": 3},
    "Elegant": {"Shirt": 5, "Sweater": 2, "Top": 1},
    "Streetwear": {"Top": 5, "Sweater": 3, "Shirt": 1},
    "Sport": {"Top": 5, "Sweater": 2},
}
STYLE_OUTER = {
    "Casual": {"Jacket": 4, "Coat": 3},
    "Elegant": {"Coat": 5, "Jacket": 2},
    "Streetwear": {"Jacket": 5, "Coat": 2},
    "Sport": {"Jacket": 5, "Coat": 1},
}
SEASON_TOP = {
    "Spring": {"Top": 3, "Shirt": 3, "Sweater": 2},
    "Summer": {"Top": 4, "Shirt": 4},
    "Autumn": {"Top": 1, "Shirt": 2, "Sweater": 5},
    "Winter": {"Sweater": 6, "Shirt": 1, "Top": 1},
}
SEASON_BOTTOM = {
    "Spring": {"Pants": 5, "Shorts": 1},
    "Summer": {"Shorts": 5, "Pants": 2},
    "Autumn": {"Pants": 5},
    "Winter": {"Pants": 5},
}
SEASON_OUTER = {
    "Spring": {"Jacket": 5},
    "Summer": {},
    "Autumn": {"Jacket": 4, "Coat": 2},
    "Winter": {"Coat": 6, "Jacket": 2},
}


def load_catalog():
    if not CATALOG.is_file() or not MODEL.is_file():
        raise FileNotFoundError("Run preprocess_dataset.py and train_model.py first.")
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if data["model_sha256"] != digest:
        raise ValueError("Catalog is outdated. Run build_catalog.py.")
    items = [r for r in data["items"] if (PROCESSED / r["path"]).is_file()]
    if not items:
        raise ValueError("No catalog images found. Run preprocessing, training and catalog building.")
    return items


def combine(style_weights, season_weights):
    return {key: value * season_weights[key] for key, value in style_weights.items()
            if key in season_weights}


def generate_outfit(catalog, style, season, rng=None):
    if style not in STYLES or season not in SEASONS:
        raise ValueError("Invalid style or season.")
    rng = rng or random.Random()
    bottom = SEASON_BOTTOM[season].copy()
    if style == "Elegant":
        bottom.pop("Shorts", None)
    if style == "Sport" and "Shorts" in bottom:
        bottom["Shorts"] *= 2
    rules = [
        ("Top", combine(STYLE_TOP[style], SEASON_TOP[season])),
        ("Bottom", bottom),
        ("Shoes", {"Shoes": 1}),
    ]
    if season != "Summer":
        rules.append(("Outerwear", combine(STYLE_OUTER[style], SEASON_OUTER[season])))
    used_images = set()
    result = []
    for slot, weights in rules:
        pool = [r for r in catalog if r["prediction"] in weights
                and r["image_id"] not in used_images]
        if not pool:
            result.append((slot, None))
            continue
        scores = [weights[r["prediction"]] * max(0.01, r["confidence"]) ** 2 for r in pool]
        selected = rng.choices(pool, weights=scores, k=1)[0]
        used_images.add(selected["image_id"])
        result.append((slot, selected))
    return result
