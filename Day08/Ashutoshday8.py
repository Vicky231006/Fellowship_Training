import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# written by ashutosh sononey
# day 8: feed the day 3 irrigation data to PyTorch one mini-batch at a time.
# a Dataset knows how to fetch one row; a DataLoader groups rows into batches.

# DATASET (the irrigation data from day 3)

df = pd.read_csv("irrigation_prediction.csv")

numeric_columns = [
    "Soil_pH", "Soil_Moisture", "Organic_Carbon",
    "Electrical_Conductivity", "Temperature_C", "Humidity",
    "Rainfall_mm", "Sunlight_Hours", "Wind_Speed_kmh",
    "Field_Area_hectare", "Previous_Irrigation_mm"
]

X = df[numeric_columns].to_numpy()

needs_water = {"Low": 0, "Medium": 1, "High": 2}
y = df["Irrigation_Need"].map(needs_water).to_numpy()

# SPLIT AND SCALE
# same manual 80/20 idea as day 1; fit the scaler on training rows only

idx = np.random.default_rng(0).permutation(len(X))
cut = int(0.8 * len(X))
tr, te = idx[:cut], idx[cut:]

mean = X[tr].mean(axis=0)
std = X[tr].std(axis=0)

Xtr = (X[tr] - mean) / std
Xte = (X[te] - mean) / std

# CUSTOM DATASET

class FarmDS(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


train_ds = FarmDS(Xtr, y[tr])
test_ds = FarmDS(Xte, y[te])

train_dl = DataLoader(
    train_ds,
    batch_size=32,
    shuffle=True
)

test_dl = DataLoader(
    test_ds,
    batch_size=32,
    shuffle=False
)

# INSPECT THE BATCHES

print("Training samples:", len(train_ds))
print("Testing samples:", len(test_ds))
print("Batches per epoch:", len(train_dl))

for i, (xb, yb) in enumerate(train_dl):
    if i < 3:
        print(
            f"Batch {i+1}: "
            f"features {tuple(xb.shape)}, "
            f"labels {tuple(yb.shape)}"
        )

# A SMALL MODEL TO PROVE THE PIPELINE WORKS

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", dev)

net = nn.Sequential(
    nn.Linear(len(numeric_columns), 32),
    nn.ReLU(),
    nn.Linear(32, 3)
).to(dev)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

# TRAIN THE BATCHES (loss recorded once per mini-batch)

loss_history = []
epochs = 5

for e in range(epochs):

    net.train()

    for xb, yb in train_dl:
        xb, yb = xb.to(dev), yb.to(dev)

        outputs = net(xb)
        loss = loss_fn(outputs, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

    print(f"Epoch {e+1}: loss={np.mean(loss_history[-len(train_dl):]):.4f}")

# TEST ACCURACY

net.eval()

correct = 0
total = 0

with torch.no_grad():
    for xb, yb in test_dl:
        xb, yb = xb.to(dev), yb.to(dev)
        correct += (net(xb).argmax(dim=1) == yb).sum().item()
        total += len(yb)

print("Test accuracy:", correct / total)

# PLOT

plt.plot(loss_history)
plt.xlabel("Mini-batch")
plt.ylabel("Cross entropy loss")
plt.title("Irrigation MLP Training Loss")
plt.savefig("irrigation_batches_loss.png")
plt.show()
