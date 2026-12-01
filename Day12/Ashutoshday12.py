import os
import subprocess

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt

# DOWNLOAD DATASET (Kaggle CLI)

if not os.path.isdir("plantdisease/PlantVillage"):
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", "emmarex/plantdisease",
         "-p", "plantdisease", "--unzip"],
        check=True
    )

DATA_DIR = "plantdisease/PlantVillage"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# TRANSFORMS

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# CUSTOM DATASET (0 = Healthy, 1 = Diseased)

class TomatoDataset(Dataset):

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        skipped = 0

        for folder in sorted(os.listdir(root_dir)):
            if not folder.startswith("Tomato"):
                continue
            label = 0 if folder == "Tomato_healthy" else 1
            folder_path = os.path.join(root_dir, folder)
            for filename in sorted(os.listdir(folder_path)):
                image_path = os.path.join(folder_path, filename)
                try:
                    with Image.open(image_path) as img:
                        img.verify()
                    self.images.append((image_path, label))
                except (UnidentifiedImageError, OSError, ValueError):
                    skipped += 1

        print("Skipped files:", skipped)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path, label = self.images[i]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


dataset = TomatoDataset(DATA_DIR, transform=transform)

labels = np.array([label for _, label in dataset.images])
class_counts = np.bincount(labels, minlength=2)

print("Original class distribution:")
print("Healthy:", class_counts[0])
print("Diseased:", class_counts[1])
print("Total:", len(dataset))

# MAKE THE DATA IMBALANCED (drop 90% of diseased images)

healthy_indices = np.where(labels == 0)[0]
diseased_indices = np.where(labels == 1)[0]

rng = np.random.default_rng(42)

retained_diseased = rng.choice(
    diseased_indices,
    size=int(len(diseased_indices) * 0.10),
    replace=False
)

imbalanced_indices = np.concatenate([
    healthy_indices,
    retained_diseased
])

rng.shuffle(imbalanced_indices)

new_labels = labels[imbalanced_indices]
new_counts = np.bincount(new_labels, minlength=2)

print("After removing 90% of diseased images:")
print("Healthy:", new_counts[0])
print("Diseased:", new_counts[1])
print("Total:", len(imbalanced_indices))
print(
    "Class percentages:",
    round(new_counts[0] / len(new_labels) * 100, 2), "% healthy,",
    round(new_counts[1] / len(new_labels) * 100, 2), "% diseased"
)

# TRAIN / VALIDATION / TEST SPLIT

train_idx, temp_idx = train_test_split(
    imbalanced_indices,
    test_size=0.30,
    random_state=42,
    stratify=labels[imbalanced_indices]
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=labels[temp_idx]
)

train_loader = DataLoader(
    Subset(dataset, train_idx),
    batch_size=32,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    Subset(dataset, val_idx),
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    Subset(dataset, test_idx),
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))

# CLASS WEIGHTS (rare class gets a bigger weight)

train_counts = np.bincount(labels[train_idx], minlength=2)
class_weights = len(train_idx) / (2 * train_counts)
weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

print("Class order: 0 = Healthy, 1 = Diseased")
print("Train class counts:", train_counts)
print("Class weights:", weights)

# TRAIN FUNCTION (one CNN with plain or weighted loss)

def train_model(loss_fn, tag):

    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.LazyLinear(2)
    ).to(device)

    dummy = torch.zeros(1, 3, 128, 128).to(device)

    with torch.no_grad():
        output = model(dummy)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    epochs = 10

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels_batch in train_loader:
            images, labels_batch = images.to(device), labels_batch.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels_batch).sum().item()
            total += labels_batch.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels_batch in val_loader:
                images, labels_batch = images.to(device), labels_batch.to(device)
                val_correct += (
                    model(images).argmax(dim=1) == labels_batch
                ).sum().item()
                val_total += labels_batch.size(0)

        val_accuracy = val_correct / val_total
        print(
            f"{tag} epoch {epoch+1}: loss={train_loss:.4f}, "
            f"train={train_accuracy:.4f}, val={val_accuracy:.4f}"
        )

    return model


# BASELINE MODEL (plain loss)

baseline_model = train_model(
    nn.CrossEntropyLoss(),
    "Baseline"
)

# WEIGHTED MODEL

weighted_model = train_model(
    nn.CrossEntropyLoss(weight=weights),
    "Weighted"
)

# TEST METRICS FOR BOTH MODELS

def test_model(model):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for images, labels_batch in test_loader:
            images = images.to(device)
            outputs = model(images)
            y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
            y_prob.extend(
                torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            )
            y_true.extend(labels_batch.numpy())

    return np.array(y_true), np.array(y_pred), np.array(y_prob)


y_true_base, y_pred_base, y_prob_base = test_model(baseline_model)
y_true_weighted, y_pred_weighted, y_prob_weighted = test_model(weighted_model)

print("Baseline classification report:")
print(classification_report(
    y_true_base, y_pred_base,
    target_names=["Healthy", "Diseased"],
    zero_division=0
))

print("Weighted classification report:")
print(classification_report(
    y_true_weighted, y_pred_weighted,
    target_names=["Healthy", "Diseased"],
    zero_division=0
))

comparison = pd.DataFrame(
    [
        {
            "Accuracy": accuracy_score(y_true_base, y_pred_base),
            "Diseased Precision": precision_score(
                y_true_base, y_pred_base, zero_division=0
            ),
            "Diseased Recall": recall_score(
                y_true_base, y_pred_base, zero_division=0
            ),
            "Diseased F1": f1_score(
                y_true_base, y_pred_base, zero_division=0
            )
        },
        {
            "Accuracy": accuracy_score(y_true_weighted, y_pred_weighted),
            "Diseased Precision": precision_score(
                y_true_weighted, y_pred_weighted, zero_division=0
            ),
            "Diseased Recall": recall_score(
                y_true_weighted, y_pred_weighted, zero_division=0
            ),
            "Diseased F1": f1_score(
                y_true_weighted, y_pred_weighted, zero_division=0
            )
        }
    ],
    index=["Baseline", "Weighted"]
)

print("Metrics comparison:")
print(comparison)

# PRECISION-RECALL CURVES

precision_base, recall_base, _ = precision_recall_curve(
    y_true_base, y_prob_base
)

precision_weighted, recall_weighted, _ = precision_recall_curve(
    y_true_weighted, y_prob_weighted
)

ap_base = average_precision_score(y_true_base, y_prob_base)
ap_weighted = average_precision_score(y_true_weighted, y_prob_weighted)

plt.figure(figsize=(8, 6))
plt.plot(
    recall_base, precision_base,
    label=f"Baseline AP = {ap_base:.3f}"
)
plt.plot(
    recall_weighted, precision_weighted,
    label=f"Weighted AP = {ap_weighted:.3f}"
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Diseased Class")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("day12_precision_recall.png")
plt.show()

cm = confusion_matrix(y_true_weighted, y_pred_weighted)
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Diseased"]
).plot(cmap="Blues", xticks_rotation=45)
plt.title("Day 12 Weighted CNN Confusion Matrix")
plt.tight_layout()
plt.savefig("day12_confusion.png")
plt.show()
