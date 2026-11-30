import numpy as np
import torch
import matplotlib.pyplot as plt

# written by ashutosh sononey
# day 5: the day 2 nitrogen -> yield regression, ported to PyTorch.
# forward and loss stay the same; the hand-written update() is replaced
# by autograd + optimizer.step().

# DATASET (same X and Y as day 2)

X = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    dtype=float
)

Y = np.array(
    [25, 30, 38, 42, 51, 57, 63, 70, 76, 85],
    dtype=float
)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", dev)

# TENSORS ON THE DEVICE
# model and data must live on the same device

x = torch.tensor(X, dtype=torch.float32, device=dev)
y = torch.tensor(Y, dtype=torch.float32, device=dev)

# PARAMETERS
# same a and b as day 2, but now PyTorch remembers their gradients

a = torch.zeros(1, device=dev, requires_grad=True)
b = torch.zeros(1, device=dev, requires_grad=True)

optimizer = torch.optim.SGD([a, b], lr=0.01)

# TRAINING LOOP

graph_mean = []
N = 500

for epoch in range(1, N):

    yp = a*x + b                    # forward
    lossc = ((yp - y)**2).mean()    # MSE loss

    optimizer.zero_grad()           # clear gradients from the last step
    lossc.backward()                # autograd fills a.grad and b.grad
    optimizer.step()                # same job as the old update() function

    graph_mean.append(lossc.item())

print("Slope (a):", a.item())
print("Intercept (b):", b.item())
print("Final loss:", graph_mean[-1])

# PLOT

plt.plot(range(1, N), graph_mean)
plt.xlabel("Epoch")
plt.ylabel("Mean squared error")
plt.title("PyTorch Gradient Descent Loss")
plt.savefig("linreg_pytorch.png")
plt.show()
