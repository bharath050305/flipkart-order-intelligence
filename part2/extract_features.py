"""
Part 2, stage 1 -- download Fashion-MNIST, carve stratified splits, and cache
frozen ResNet-18 backbone features for every image (feature extraction).

This is the slow step (one forward pass per image through the frozen
backbone); everything downstream (train_and_evaluate.py) trains only a small
head on these cached feature vectors, which is near-instant.

Run from repo root: python part2/extract_features.py
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torchvision import datasets
from torchvision.models import ResNet18_Weights, resnet18

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "fashion_mnist_raw")
CACHE_DIR = os.path.join(ROOT, "data", "feature_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

INPUT_SIZE = 224  # exact input size expected by the ImageNet-pretrained ResNet-18 backbone
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BATCH_SIZE = 256

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def preprocess_batch(uint8_imgs):
    """uint8 [B,28,28] -> normalized ImageNet-ready [B,3,224,224] float tensor."""
    imgs = uint8_imgs.float() / 255.0
    imgs = imgs.unsqueeze(1).repeat(1, 3, 1, 1)  # replicate grayscale -> 3 channels
    imgs = F.interpolate(imgs, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    imgs = (imgs - IMAGENET_MEAN) / IMAGENET_STD
    return imgs


def build_frozen_backbone():
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()  # expose the 512-d penultimate feature vector
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


@torch.no_grad()
def extract(backbone, data, batch_size=BATCH_SIZE):
    feats = []
    n = data.shape[0]
    for i in range(0, n, batch_size):
        batch = data[i:i + batch_size]
        x = preprocess_batch(batch)
        f = backbone(x)
        feats.append(f)
        if (i // batch_size) % 20 == 0:
            print(f"  ... {i + len(batch)}/{n}", flush=True)
    return torch.cat(feats, dim=0)


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    print("Downloading Fashion-MNIST (torchvision, pinned source: zalandoresearch/fashion-mnist) ...")
    train_full = datasets.FashionMNIST(root=RAW_DIR, train=True, download=True)
    test_full = datasets.FashionMNIST(root=RAW_DIR, train=False, download=True)

    train_data, train_targets = train_full.data, train_full.targets
    test_data, test_targets = test_full.data, test_full.targets
    print("Full train:", train_data.shape, "Full test:", test_data.shape)

    idx_all = np.arange(len(train_targets))
    train_idx, val_idx = train_test_split(
        idx_all, test_size=5000, stratify=train_targets.numpy(), random_state=42
    )
    print(f"Split sizes -> train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_targets)}")

    backbone = build_frozen_backbone()

    splits = {
        "train": (train_data[train_idx], train_targets[train_idx]),
        "val": (train_data[val_idx], train_targets[val_idx]),
        "test": (test_data, test_targets),
    }

    for name, (data, targets) in splits.items():
        cache_path = os.path.join(CACHE_DIR, f"{name}_features.pt")
        if os.path.exists(cache_path):
            print(f"{name}: cache already exists at {cache_path}, skipping")
            continue
        print(f"Extracting features for split '{name}' ({len(targets)} images) ...")
        t0 = time.time()
        feats = extract(backbone, data)
        dt = time.time() - t0
        print(f"  done in {dt:.1f}s ({len(targets)/dt:.1f} img/s)")
        torch.save({"features": feats, "labels": targets.clone()}, cache_path)
        print(f"  saved -> {cache_path}")

    # keep the raw index split + a handful of raw test images around for later stages
    np.save(os.path.join(CACHE_DIR, "train_idx.npy"), train_idx)
    np.save(os.path.join(CACHE_DIR, "val_idx.npy"), val_idx)
    torch.save(test_data, os.path.join(CACHE_DIR, "test_raw_images.pt"))
    torch.save(test_targets, os.path.join(CACHE_DIR, "test_raw_labels.pt"))
    print("\nFeature extraction complete.")


if __name__ == "__main__":
    main()
