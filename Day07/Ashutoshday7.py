import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# written by ashutosh sononey
# day 7: make the day 6 soil network steadier with BatchNorm and Dropout.
# both models train on the same split, so the curves can be compared.

# SIMULATED SOIL DATA (same as day 6)

np.random.seed(42)

sand = np.random.uniform(0, 100, 1000)
clay = np.random.uniform(0, 100 - sand, 1000)
silt = 100 - sand - clay

ph = np.random.uniform(4, 9, 1000)
organic_matter = np.random.uniform(0, 10, 1000)

X = np.column_stack([
    sand, silt, clay, ph, organic_matter
])

labels = []

for i in range(len(X)):
    if clay[i] >= 40:
        labels.append(0)       # Clay
    elif sand[i] >= 60:
        labels.append(1)       # Sand
    elif silt[i] >= 50:
        labels.append(3)       # Silt
    else:
        labels.append(2)       # Loam

y = np.array(labels)

# TRAIN AND TEST SPLIT

Xtr, Xte, ytr, yte = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
Xtr = scaler.fit_transform(Xtr)
Xte = scaler.transform(Xte)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", dev)

Xtr = torch.tensor(Xtr, dtype=torch.float32, device=dev)
Xte = torch.tensor(Xte, dtype=torch.float32, device=dev)

ytr = torch.tensor(ytr, dtype=torch.long, device=dev)
yte = torch.tensor(yte, dtype=torch.long, device=dev)

# DAY 6 MODEL (plain MLP, kept for comparison)

model_day_6 = nn.Sequential(
    nn.Linear(5, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 4)
).to(dev)

# DAY 7 MODEL (BatchNorm + Dropout)

model_day_7 = nn.Sequential(
    nn.Linear(5, 32),
    nn.BatchNorm1d(32),
    nn.ReLU(),
    nn.Dropout(0.3),

    nn.Linear(32, 16),
    nn.BatchNorm1d(16),
    nn.ReLU(),
    nn.Dropout(0.3),

    nn.Linear(16, 4)
).to(dev)

loss_fn = nn.CrossEntropyLoss()

opt_a = optim.Adam(model_day_6.parameters(), lr=1e-3)
opt_b = optim.Adam(model_day_7.parameters(), lr=1e-3)

# TRAIN FUNCTION
# model.train() for updating, model.eval() for checking:
# dropout and BatchNorm behave differently in the two modes

def train(model, optimizer, epochs=50):

    train_loss, val_loss = [], []
    train_acc, val_acc = [], []

    for e in range(epochs):

        model.train()

        outputs = model(Xtr)
        loss = loss_fn(outputs, ytr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        train_loss.append(loss.item())
        train_acc.append((predictions == ytr).float().mean().item())

        model.eval()

        with torch.no_grad():
            val_outputs = model(Xte)
            val_loss_value = loss_fn(val_outputs, yte)
            val_predictions = val_outputs.argmax(dim=1)

        val_loss.append(val_loss_value.item())
        val_acc.append((val_predictions == yte).float().mean().item())

    return train_loss, val_loss, train_acc, val_acc


a_train_loss, a_val_loss, a_train_acc, a_val_acc = train(
    model_day_6, opt_a
)

b_train_loss, b_val_loss, b_train_acc, b_val_acc = train(
    model_day_7, opt_b
)

print("Day 6 validation accuracy:", a_val_acc[-1])
print("Day 7 validation accuracy:", b_val_acc[-1])

# PLOT (comparison)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(a_train_loss, label="Day 6 train")
plt.plot(a_val_loss, label="Day 6 validation")
plt.plot(b_train_loss, label="Day 7 train")
plt.plot(b_val_loss, label="Day 7 validation")
plt.title("Loss comparison")
plt.xlabel("Epoch")
plt.ylabel("Cross entropy loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(a_val_acc, label="Day 6 validation")
plt.plot(b_val_acc, label="Day 7 validation")
plt.plot(a_train_acc, label="Day 6 train")
plt.plot(b_train_acc, label="Day 7 train")
plt.title("Accuracy comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("soil_regularisation_comparison.png")
plt.show()
