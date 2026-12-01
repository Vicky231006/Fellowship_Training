import os
import subprocess
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import models
from torchvision.transforms import v2
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# DOWNLOAD DATASET (Kaggle CLI)

if not os.path.isdir("tomatoleaf/tomato/train"):
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", "kaustubhb999/tomatoleaf",
         "-p", "tomatoleaf", "--unzip"],
        check=True
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# TRANSFORMS
# augmentation only on training images; validation gets no random changes

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transform = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(224),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(0.3, 0.3, 0.3),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean, std)
])

val_transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((224, 224)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean, std)
])

# DATASETS AND LOADERS

train_dataset = ImageFolder(
    "tomatoleaf/tomato/train",
    transform=train_transform
)

val_dataset = ImageFolder(
    "tomatoleaf/tomato/val",
    transform=val_transform
)

classes = train_dataset.classes
num_classes = len(classes)

print("Number of classes:", num_classes)
print("Classes:", classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

images, labels = next(iter(train_loader))
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

# MODEL (ResNet18 with a frozen ImageNet backbone and a new head)

model = models.resnet18(weights="DEFAULT")

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(512, num_classes)
model = model.to(device)

trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
total_params = sum(p.numel() for p in model.parameters())

print("Trainable parameters:", trainable_params)
print("Total parameters:", total_params)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

# TRAINING LOOP (keep the best model on validation accuracy)

epochs = 10
best_val_accuracy = 0
best_model_weights = copy.deepcopy(model.state_dict())
history = []

for epoch in range(epochs):

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total

    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total
    history.append((train_loss, train_accuracy, val_accuracy))

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_model_weights = copy.deepcopy(model.state_dict())

    print(
        f"Epoch {epoch+1}: loss={train_loss:.4f}, "
        f"train={train_accuracy:.2f}%, val={val_accuracy:.2f}%"
    )

model.load_state_dict(best_model_weights)

# VALIDATION REPORT

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
        y_true.extend(labels.numpy())

print("Validation samples:", len(y_true))
print(classification_report(y_true, y_pred, target_names=classes, digits=4))

cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
).plot(cmap="Blues", xticks_rotation=45)
plt.title("Day 11 Transfer Learning Confusion Matrix")
plt.tight_layout()
plt.savefig("day11_confusion.png")
plt.show()

# PLOT

plt.plot([x[0] for x in history], label="Train loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Day 11 Transfer Learning Loss")
plt.savefig("day11_loss.png")
plt.show()
