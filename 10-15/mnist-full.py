#!/usr/bin/env python3
"""
MNIST Classification Demo — 10 Epochs
-------------------------------------
A simple feed-forward neural network on MNIST
with dropout regularization and visualization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import time

# -------------------------
# 1. Configuration
# -------------------------
BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Training on {DEVICE.upper()}")

# -------------------------
# 2. Data Loading
# -------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_ds = datasets.MNIST('data', train=True, download=True, transform=transform)
test_ds  = datasets.MNIST('data', train=False, transform=transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=1000, shuffle=False)

# -------------------------
# 3. Model Definition
# -------------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.drop2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = F.relu(self.fc1(x))
        x = self.drop1(x)
        x = F.gelu(self.fc2(x))
        x = self.drop2(x)
        return self.fc3(x)

model = MLP().to(DEVICE)
print(model)

# -------------------------
# 4. Loss & Optimizer
# -------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -------------------------
# 5. Training Loop
# -------------------------
train_losses, test_accs = [], []

start_time = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0

    for X, y in train_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    # Evaluate on test set
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            preds = model(X).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = correct / total * 100
    test_accs.append(acc)

    print(f"Epoch {epoch:02d}/{EPOCHS} — Loss: {avg_loss:.4f} — Test Acc: {acc:.2f}%")

print(f"Training complete in {(time.time() - start_time)/60:.2f} min")

# -------------------------
# 6. Visualization
# -------------------------
plt.figure(figsize=(6,4))
plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('Loss Curve (MNIST MLP)')
plt.grid(True); plt.legend()
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.show()

# -------------------------
# 7. Confusion Matrix
# -------------------------
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for X, y in test_loader:
        X = X.to(DEVICE)
        preds = model(X).argmax(1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y.numpy())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, cmap='Blues', annot=False, xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix (MNIST)")
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# -------------------------
# 8. Sample Predictions
# -------------------------
samples = 8
test_iter = iter(test_loader)
images, labels = next(test_iter)
images, labels = images[:samples], labels[:samples]
with torch.no_grad():
    preds = model(images.to(DEVICE)).argmax(1).cpu()

plt.figure(figsize=(10,2))
for i in range(samples):
    plt.subplot(1, samples, i+1)
    plt.imshow(images[i].squeeze(), cmap='gray')
    color = "green" if preds[i]==labels[i] else "red"
    plt.title(f"P:{preds[i].item()} / T:{labels[i].item()}", color=color, fontsize=10)
    plt.axis('off')
plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=12)
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=150)
plt.show()
