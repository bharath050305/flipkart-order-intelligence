"""
Part 3, Tasks 3-4 -- real tool implementations that load Part 1's and Part 2's
saved artifacts. Nothing here is a hardcoded stand-in: check_return_risk calls
the actual saved RandomForest pipeline's predict_proba, and
classify_product_image runs the actual saved ResNet-18+head model on a real
.png file.
"""
import json
import os

import joblib
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RETURN_MODEL_PATH = os.path.join(ROOT, "models", "return_risk_model.pkl")
RETURN_META_PATH = os.path.join(ROOT, "models", "return_risk_meta.json")
PRODUCT_MODEL_PATH = os.path.join(ROOT, "models", "product_classifier.pt")
PRODUCT_META_PATH = os.path.join(ROOT, "models", "product_classifier_meta.json")

_return_model = None
_return_meta = None
_product_model = None
_product_meta = None

REQUIRED_ORDER_FIELDS = [
    "price_inr", "discount_pct", "customer_tenure_days", "num_previous_orders",
    "num_previous_returns", "delivery_distance_km", "delivery_days",
    "is_weekend_order", "rating_given", "product_category", "payment_method",
]


def _load_return_model():
    global _return_model, _return_meta
    if _return_model is None:
        _return_model = joblib.load(RETURN_MODEL_PATH)
        with open(RETURN_META_PATH) as f:
            _return_meta = json.load(f)
    return _return_model, _return_meta


def check_return_risk(order_features: dict) -> dict:
    """Loads Part 1's tuned RandomForest pipeline (models/return_risk_model.pkl)
    and returns its predicted return probability plus a risk bucket anchored to
    t*_rf (the F1-maximising threshold computed on THIS model's own predict_proba
    on Part 1's held-out test split -- see PART1_REPORT.md Task 9).

    Bucket cut points, stated explicitly: "Low" if probability < t*_rf,
    "High" if probability >= t*_rf + 0.15, else "Medium".
    """
    model, meta = _load_return_model()
    t_star = meta["t_star_rf"]

    missing = [f for f in REQUIRED_ORDER_FIELDS if f not in order_features]
    if missing:
        return {"error": f"Missing required order_features: {missing}"}

    row = pd.DataFrame([{f: order_features[f] for f in REQUIRED_ORDER_FIELDS}])
    proba = float(model.predict_proba(row)[0, 1])

    if proba < t_star:
        bucket = "Low"
    elif proba >= t_star + 0.15:
        bucket = "High"
    else:
        bucket = "Medium"

    return {
        "return_probability": round(proba, 4),
        "risk_bucket": bucket,
        "t_star_rf": t_star,
        "cut_points": f"Low: <{t_star:.2f} | Medium: [{t_star:.2f}, {t_star+0.15:.2f}) | High: >={t_star+0.15:.2f}",
    }


class _Head(torch.nn.Module):
    def __init__(self, in_dim=512, hidden=256, n_classes=10):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.3),
            torch.nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class _ProductClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        backbone = resnet18(weights=None)
        backbone.fc = torch.nn.Identity()
        self.backbone = backbone
        self.head = _Head()

    def forward(self, x):
        return self.head(self.backbone(x))


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
INPUT_SIZE = 224


def _load_product_model():
    global _product_model, _product_meta
    if _product_model is None:
        _product_model = _ProductClassifier()
        _product_model.load_state_dict(torch.load(PRODUCT_MODEL_PATH, map_location="cpu"))
        _product_model.eval()
        with open(PRODUCT_META_PATH) as f:
            _product_meta = json.load(f)
    return _product_model, _product_meta


def classify_product_image(image_path: str) -> dict:
    """Loads Part 2's saved ResNet-18+head classifier (models/product_classifier.pt)
    and runs it on a real .png product photo (e.g. one of the files exported to
    data/sample_images/ in Part 2 Task 8), returning the predicted category label
    and the model's softmax confidence for that prediction.
    """
    if not os.path.isabs(image_path):
        candidate = os.path.join(ROOT, image_path)
        if os.path.exists(candidate):
            image_path = candidate
    if not os.path.exists(image_path):
        return {"error": f"Image not found: {image_path}"}

    model, meta = _load_product_model()
    class_names = meta["class_names"]

    img = Image.open(image_path).convert("L")
    import numpy as np
    arr = torch.from_numpy(np.array(img, dtype="uint8")).unsqueeze(0)
    x = arr.float() / 255.0
    x = x.unsqueeze(1).repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])

    return {
        "predicted_category": class_names[pred_idx],
        "confidence": round(confidence, 4),
        "image_path": image_path,
    }


if __name__ == "__main__":
    print("check_return_risk demo:")
    demo_order = {
        "price_inr": 1800, "discount_pct": 45, "customer_tenure_days": 30,
        "num_previous_orders": 1, "num_previous_returns": 0, "delivery_distance_km": 500,
        "delivery_days": 6, "is_weekend_order": 1, "rating_given": None,
        "product_category": "Apparel", "payment_method": "COD",
    }
    print(check_return_risk(demo_order))

    sample_dir = os.path.join(ROOT, "data", "sample_images")
    if os.path.isdir(sample_dir):
        files = sorted(os.listdir(sample_dir))
        if files:
            print("\nclassify_product_image demo:")
            print(classify_product_image(os.path.join(sample_dir, files[0])))
