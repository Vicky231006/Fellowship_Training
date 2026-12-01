import os
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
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

# TRANSFORMS (same resize and normalisation for every split)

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
print("Total valid images:", len(dataset))

# TRAIN / VALIDATION / TEST SPLIT

train_labels = [label for _, label in dataset.images]
indices = np.arange(len(dataset))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=train_labels
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=[train_labels[i] for i in temp_idx]
)

train_loader = DataLoader(
    Subset(dataset, train_idx),
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    Subset(dataset, val_idx),
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    Subset(dataset, test_idx),
    batch_size=32,
    shuffle=False
)

images, labels = next(iter(train_loader))
print("Batch shape:", images.shape, labels.shape)

# THE NETWORK (Conv2d -> MaxPool2d -> Linear)

net = nn.Sequential(
    nn.Conv2d(3, 16, 3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.LazyLinear(2)
).to(device)

dummy = torch.zeros(1, 3, 128, 128).to(device)

with torch.no_grad():
    output = net(dummy)

print("Output shape:", output.shape)

# CLASS WEIGHTS (the two classes are not perfectly balanced)

train_targets = [dataset.images[i][1] for i in train_idx]
class_counts = np.bincount(train_targets, minlength=2)
class_weights = len(train_targets) / (2 * class_counts)
weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

loss_fn = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(net.parameters(), lr=0.001)

print("Class counts:", class_counts)
print("Class weights:", weights)

# TRAINING LOOP

epochs = 10
history = []

for epoch in range(epochs):

    net.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = net(images)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    net.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            val_correct += (net(images).argmax(dim=1) == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total
    history.append((train_loss, train_accuracy, val_accuracy))

    print(
        f"Epoch {epoch+1}: loss={train_loss:.4f}, "
        f"train={train_accuracy:.2f}%, val={val_accuracy:.2f}%"
    )

# TEST REPORT

net.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = net(images)
        y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
        y_true.extend(labels.numpy())

print(classification_report(
    y_true, y_pred,
    target_names=["Healthy", "Diseased"],
    digits=4
))

cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Diseased"]
).plot(cmap="Blues")
plt.title("Day 9 CNN Confusion Matrix")
plt.savefig("day9_confusion.png")
plt.show()

# PLOT

plt.plot([x[0] for x in history], label="Train loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Day 9 CNN Training Loss")
plt.savefig("day9_loss.png")
plt.show()
