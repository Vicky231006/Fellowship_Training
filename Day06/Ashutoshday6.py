import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# written by ashutosh sononey
# day 6: a small MLP that reads soil composition and names the soil type.
# four outputs -> Clay, Sand, Loam, Silt; the highest one wins.

# SIMULATED SOIL DATA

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
soil_names = ["Clay", "Sand", "Loam", "Silt"]

print("Feature shape:", X.shape)
print("Label shape:", y.shape)
print("Class counts:", np.bincount(y))

# TRAIN AND TEST SPLIT
# standardise with training statistics only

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

# THE NETWORK
# two hidden layers; no softmax because CrossEntropyLoss already does it

net = nn.Sequential(
    nn.Linear(5, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 4)
).to(dev)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

# TRAINING LOOP

epochs = 500
loss_history = []
accuracy_history = []

for e in range(epochs):

    outputs = net(Xtr)
    loss = loss_fn(outputs, ytr)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    predictions = outputs.argmax(dim=1)
    accuracy = (predictions == ytr).float().mean()

    loss_history.append(loss.item())
    accuracy_history.append(accuracy.item())

    if (e + 1) % 100 == 0:
        print(
            f"Epoch {e+1}: "
            f"Loss={loss.item():.4f}, "
            f"Accuracy={accuracy.item():.4f}"
        )

# TEST ACCURACY

net.eval()

with torch.no_grad():
    outputs = net(Xte)
    predictions = outputs.argmax(dim=1)
    test_accuracy = (predictions == yte).float().mean()

print("Test accuracy:", test_accuracy.item())
print(
    "One prediction:", soil_names[predictions[0].item()],
    "| actual:", soil_names[yte[0].item()]
)

# PLOT

plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Cross entropy loss")
plt.title("Soil MLP Training Loss")
plt.savefig("soil_mlp_loss.png")
plt.show()

plt.plot(accuracy_history)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Soil MLP Training Accuracy")
plt.savefig("soil_mlp_accuracy.png")
plt.show()
