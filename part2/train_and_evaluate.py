"""
Part 2, stage 2 -- train a classifier head on cached frozen-backbone features
(feature extraction), fall back to gradual-unfreezing fine-tuning if the
val accuracy bar isn't met, evaluate on the untouched test split, and save
the final artifact + sample images + report.

Run from repo root AFTER part2/extract_features.py has finished:
    python part2/train_and_evaluate.py
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torchvision.models import ResNet18_Weights, resnet18

from extract_features import (
    CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, preprocess_batch,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "data", "feature_cache")
MODEL_PATH = os.path.join(ROOT, "models", "product_classifier.pt")
SAMPLE_DIR = os.path.join(ROOT, "data", "sample_images")

FEATURE_EXTRACTION_EPOCHS = 15
FINE_TUNE_EPOCHS = 5
BATCH_SIZE = 256
HEAD_LR = 1e-3
FINE_TUNE_LR = 1e-4
VAL_ACC_BAR = 0.80

report_lines = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    report_lines.append(line)


def section(title):
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


class Head(nn.Module):
    def __init__(self, in_dim=512, hidden=256, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, n_classes)
        )

    def forward(self, x):
        return self.net(x)


class ProductClassifier(nn.Module):
    """Full deployable model: frozen/fine-tuned ResNet-18 backbone + classifier head."""

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = Head()

    def forward(self, x):
        return self.head(self.backbone(x))


def train_head_on_features(train_feats, train_labels, val_feats, val_labels, epochs=FEATURE_EXTRACTION_EPOCHS):
    head = Head()
    opt = torch.optim.Adam(head.parameters(), lr=HEAD_LR)
    n = train_feats.shape[0]
    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb, yb = train_feats[idx], train_labels[idx]
            opt.zero_grad()
            logits = head(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / n

        head.eval()
        with torch.no_grad():
            val_logits = head(val_feats)
            val_pred = val_logits.argmax(1)
            val_acc = (val_pred == val_labels).float().mean().item()
        history.append((epoch, train_loss, val_acc))
        log(f"  epoch {epoch:2d}/{epochs}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}")
    return head, history


def fine_tune_backbone(model, train_idx, train_data_raw, train_labels_raw, val_data_raw, val_labels_raw,
                        epochs=FINE_TUNE_EPOCHS):
    """Unfreeze layer4 (late layers) only, keep layer1-3 (early/middle) frozen; train end-to-end."""
    for name, p in model.backbone.named_parameters():
        p.requires_grad = name.startswith("layer4") or name.startswith("fc")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=FINE_TUNE_LR)

    n = train_data_raw.shape[0]
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb = preprocess_batch(train_data_raw[idx])
            yb = train_labels_raw[idx]
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / n

        model.eval()
        val_preds = []
        with torch.no_grad():
            for i in range(0, val_data_raw.shape[0], BATCH_SIZE):
                xb = preprocess_batch(val_data_raw[i:i + BATCH_SIZE])
                val_preds.append(model(xb).argmax(1))
        val_pred = torch.cat(val_preds)
        val_acc = (val_pred == val_labels_raw).float().mean().item()
        history.append((epoch, train_loss, val_acc))
        log(f"  fine-tune epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}")
    return model, history


@torch.no_grad()
def evaluate_on_raw(model, data_raw, labels_raw, batch_size=BATCH_SIZE):
    model.eval()
    preds = []
    for i in range(0, data_raw.shape[0], batch_size):
        xb = preprocess_batch(data_raw[i:i + batch_size])
        preds.append(model(xb).argmax(1))
    return torch.cat(preds), labels_raw


def main():
    torch.set_num_threads(os.cpu_count() or 8)

    section("Loading cached features")
    train_cache = torch.load(os.path.join(CACHE_DIR, "train_features.pt"))
    val_cache = torch.load(os.path.join(CACHE_DIR, "val_features.pt"))
    test_cache = torch.load(os.path.join(CACHE_DIR, "test_features.pt"))
    train_feats, train_labels = train_cache["features"], train_cache["labels"]
    val_feats, val_labels = val_cache["features"], val_cache["labels"]
    test_feats, test_labels = test_cache["features"], test_cache["labels"]
    log(f"train features: {tuple(train_feats.shape)}  val: {tuple(val_feats.shape)}  test: {tuple(test_feats.shape)}")

    section("TASK 3 -- Feature extraction: train classifier head only")
    log(f"Backbone: ResNet-18 (ImageNet-pretrained), input size {INPUT_SIZE}x{INPUT_SIZE}, "
        f"early/middle layers (conv1, layer1-3) frozen for this stage.")
    log(f"Head: Linear(512,256) -> ReLU -> Dropout(0.3) -> Linear(256,10)")
    log(f"Optimizer: Adam, lr={HEAD_LR}, batch_size={BATCH_SIZE}, epochs={FEATURE_EXTRACTION_EPOCHS}")
    head, fe_history = train_head_on_features(train_feats, train_labels, val_feats, val_labels)
    fe_val_acc = fe_history[-1][2]
    log(f"\nFeature-extraction-only final val accuracy: {fe_val_acc:.4f}")

    model = ProductClassifier()
    backbone_full = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone_full.fc = nn.Identity()
    model.backbone.load_state_dict(backbone_full.state_dict())
    model.head.load_state_dict(head.state_dict())

    fine_tuned = False
    ft_val_acc = None
    if fe_val_acc < VAL_ACC_BAR:
        section("TASK 4 -- Fine-tuning (val accuracy below 80% bar)")
        log(f"Feature-extraction val accuracy {fe_val_acc:.4f} < {VAL_ACC_BAR}: "
            f"unfreezing layer4 (late layers only; conv1/layer1-3 stay frozen) and "
            f"continuing training end-to-end at a lower learning rate.")
        train_idx = np.load(os.path.join(CACHE_DIR, "train_idx.npy"))
        val_idx = np.load(os.path.join(CACHE_DIR, "val_idx.npy"))
        from torchvision import datasets
        raw_dir = os.path.join(ROOT, "data", "fashion_mnist_raw")
        train_full = datasets.FashionMNIST(root=raw_dir, train=True, download=False)
        train_data_raw = train_full.data[train_idx]
        train_labels_raw = train_full.targets[train_idx]
        val_data_raw = train_full.data[val_idx]
        val_labels_raw = train_full.targets[val_idx]

        model, ft_history = fine_tune_backbone(
            model, train_idx, train_data_raw, train_labels_raw, val_data_raw, val_labels_raw
        )
        ft_val_acc = ft_history[-1][2]
        fine_tuned = True
        log(f"\nFine-tuning final val accuracy: {ft_val_acc:.4f}")
        log(f"\nBefore/after fine-tuning val accuracy: {fe_val_acc:.4f} -> {ft_val_acc:.4f}")
    else:
        section("TASK 4 -- Fine-tuning check")
        log(f"Feature-extraction val accuracy {fe_val_acc:.4f} >= {VAL_ACC_BAR} bar: "
            f"feature extraction alone was sufficient, fine-tuning was not required.")
        log(f"Before/after (n/a, no fine-tuning run): {fe_val_acc:.4f} -> {fe_val_acc:.4f}")

    section("TASK 5 -- Final test-set evaluation")
    if fine_tuned:
        from torchvision import datasets
        raw_dir = os.path.join(ROOT, "data", "fashion_mnist_raw")
        test_full = datasets.FashionMNIST(root=raw_dir, train=False, download=False)
        test_pred, test_true = evaluate_on_raw(model, test_full.data, test_full.targets)
    else:
        model.eval()
        with torch.no_grad():
            test_pred = model.head(test_feats).argmax(1)
        test_true = test_labels

    test_acc = (test_pred == test_true).float().mean().item()
    log(f"Final held-out TEST accuracy: {test_acc:.4f}")

    cm = confusion_matrix(test_true.numpy(), test_pred.numpy())
    log("\n10x10 confusion matrix (rows=true, cols=pred):")
    header = "        " + " ".join(f"{c[:4]:>5}" for c in CLASS_NAMES)
    log(header)
    for i, row in enumerate(cm):
        log(f"{CLASS_NAMES[i][:7]:>7} " + " ".join(f"{v:5d}" for v in row))

    prec, rec, f1, support = precision_recall_fscore_support(test_true.numpy(), test_pred.numpy(), labels=list(range(10)))
    log("\nPer-class precision/recall/F1:")
    for i, name in enumerate(CLASS_NAMES):
        log(f"  {name:<14} precision={prec[i]:.4f}  recall={rec[i]:.4f}  f1={f1[i]:.4f}  support={support[i]}")

    section("TASK 6 -- Confusion pattern analysis")
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j:
                pairs.append((cm_off[i, j] + cm_off[j, i], i, j))
    pairs.sort(reverse=True)
    top_pairs = []
    seen = set()
    for total, i, j in pairs:
        key = tuple(sorted((i, j)))
        if key in seen:
            continue
        seen.add(key)
        top_pairs.append((total, i, j))
        if len(top_pairs) == 3:
            break
    for total, i, j in top_pairs:
        log(f"  {CLASS_NAMES[i]} <-> {CLASS_NAMES[j]}: {cm[i][j]} + {cm[j][i]} = {total} confused examples")

    explanations = {
        frozenset(["Shirt", "T-shirt/top"]): (
            "Shirt vs T-shirt/top: both are upper-body garments photographed flat/front-on at "
            "28x28 resolution, sharing a near-identical rectangular torso silhouette with short "
            "sleeve stubs; the only distinguishing cues (collar, button placket) are only a few "
            "pixels wide and are easily lost at this resolution, so the classifier plausibly "
            "conflates them."
        ),
        frozenset(["Shirt", "Coat"]): (
            "Shirt vs Coat: both are long-sleeved upper-body garments with a similar boxy "
            "outline; a Coat differs mainly by being slightly bulkier/longer, a cue that is "
            "subtle at low resolution, making the two silhouettes easy to confuse."
        ),
        frozenset(["Shirt", "Pullover"]): (
            "Shirt vs Pullover: both share a boxy torso-plus-sleeves silhouette without a "
            "clearly visible front opening at 28x28 resolution, so the model has little signal "
            "beyond overall garment outline to separate them."
        ),
        frozenset(["Sneaker", "Ankle boot"]): (
            "Sneaker vs Ankle boot: both are low-profile footwear photographed in side profile "
            "with a similar sole-and-upper silhouette; the main difference (boot height around "
            "the ankle) is a small number of pixels and easily blurred away by the 28->224 "
            "upsampling, so the shapes look almost identical to the model."
        ),
        frozenset(["Sneaker", "Sandal"]): (
            "Sneaker vs Sandal: both are low-cut athletic-style footwear with a similar sole "
            "shape from the side; the open strap structure of a sandal is a fine detail that "
            "can be washed out by the low native resolution, leaving mostly the same outline."
        ),
        frozenset(["Pullover", "Coat"]): (
            "Pullover vs Coat: both are loose long-sleeved upper-body garments with a very "
            "similar boxy outline in a single 28x28 side/front view, differing mainly in subtle "
            "cues like collar/lapel and thickness that this resolution barely captures."
        ),
    }
    for total, i, j in top_pairs:
        key = frozenset([CLASS_NAMES[i], CLASS_NAMES[j]])
        expl = explanations.get(key, (
            f"{CLASS_NAMES[i]} vs {CLASS_NAMES[j]}: both classes share a broadly similar "
            "silhouette/outline at 28x28 source resolution, so fine distinguishing details are "
            "easily lost, making this a visually plausible confusion."
        ))
        log(f"\n  {expl}")

    section("TASK 7/8 -- Save artifact + sample images")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    log(f"Saved full model (backbone + head) state_dict to {MODEL_PATH}")

    # sanity check reload: run the reloaded model on one real raw test image and
    # confirm its prediction matches the in-memory model's prediction for that image
    reload_model = ProductClassifier()
    reload_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    reload_model.eval()
    sample_raw = torch.load(os.path.join(CACHE_DIR, "test_raw_images.pt"))[:8]
    with torch.no_grad():
        x = preprocess_batch(sample_raw)
        pred_reload = reload_model(x).argmax(1)
        pred_live = model(x).argmax(1)
    assert torch.equal(pred_reload, pred_live), "Reloaded model predictions differ from live model!"
    log("Sanity check passed: reloaded model predictions match in-memory model on sample images.")

    os.makedirs(SAMPLE_DIR, exist_ok=True)
    from torchvision import datasets
    raw_dir = os.path.join(ROOT, "data", "fashion_mnist_raw")
    test_full = datasets.FashionMNIST(root=raw_dir, train=False, download=False)
    rng = np.random.default_rng(42)
    chosen_classes = rng.choice(10, size=8, replace=False)
    saved = []
    for rank, cls in enumerate(chosen_classes):
        idx = int(np.where(test_full.targets.numpy() == cls)[0][0])
        img_arr = test_full.data[idx].numpy().astype(np.uint8)
        label_slug = CLASS_NAMES[cls].lower().replace("/", "_").replace(" ", "_")
        fname = f"{rank:02d}_{label_slug}.png"
        Image.fromarray(img_arr, mode="L").save(os.path.join(SAMPLE_DIR, fname))
        saved.append(fname)
    log(f"Exported {len(saved)} real test-split images to {SAMPLE_DIR}: {saved}")

    meta = {
        "test_accuracy": test_acc,
        "feature_extraction_val_acc": fe_val_acc,
        "fine_tuned": fine_tuned,
        "fine_tune_val_acc": ft_val_acc,
        "class_names": CLASS_NAMES,
        "input_size": INPUT_SIZE,
        "sample_images": saved,
        "top_confusion_pairs": [[CLASS_NAMES[i], CLASS_NAMES[j], int(t)] for t, i, j in top_pairs],
    }
    with open(os.path.join(ROOT, "models", "product_classifier_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    report_path = os.path.join(ROOT, "PART2_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Part 2 Report -- Product Image Categoriser\n\n```\n")
        f.write("\n".join(report_lines))
        f.write("\n```\n")
    print(f"\nFull report written to {report_path}")


if __name__ == "__main__":
    main()
