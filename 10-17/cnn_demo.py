#!/usr/bin/env python3
"""
Convolutional Neural Network (CNN) on MNIST
-------------------------------------------
Uses two Conv2d layers and trains for 10 epochs.
Includes visualization of loss, confusion matrix, and sample predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import time

# -----------------------------
# 1. Setup
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001
print(f"Training on {DEVICE.upper()}")

# -----------------------------
# 2. Data Loading
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_ds = datasets.MNIST("data", train=True, download=True, transform=transform)
test_ds  = datasets.MNIST("data", train=False, transform=transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=1000, shuffle=False)

# -----------------------------
# 3. CNN Model Definition
# -----------------------------
class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        # input: 1x28x28
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # 32x28x28
        self.pool  = nn.MaxPool2d(2, 2)                         # 32x14x14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # 64x14x14
        self.fc1   = nn.Linear(64*7*7, 128)
        self.fc2   = nn.Linear(128, 10)
        self.drop  = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)

model = ConvNet().to(DEVICE)
print(model)

# -----------------------------
# 4. Loss & Optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# 5. Training Loop
# -----------------------------
train_losses, test_accs = [], []
start = time.time()

for epoch in range(1, EPOCHS+1):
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

    # Evaluate
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            preds = model(X).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = 100 * correct / total
    test_accs.append(acc)
    print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {avg_loss:.4f} | Test Acc: {acc:.2f}%")

print(f"\nTraining complete in {(time.time() - start)/60:.2f} min")

# -----------------------------
# 6. Visualization: Loss Curve
# -----------------------------
plt.figure(figsize=(6,4))
plt.plot(train_losses, marker='o')
plt.title("Training Loss (CNN on MNIST)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn_loss_curve.png", dpi=150)
plt.show()

# -----------------------------
# 7. Confusion Matrix
# -----------------------------
y_true, y_pred = [], []
model.eval()
with torch.no_grad():
    for X, y in test_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        preds = model(X).argmax(1)
        y_true.extend(y.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (CNN on MNIST)")
plt.tight_layout()
plt.savefig("cnn_confusion_matrix.png", dpi=150)
plt.show()

# -----------------------------
# 8. Visualization: Sample Predictions
# -----------------------------
model.eval()
data_iter = iter(test_loader)
images, labels = next(data_iter)
images, labels = images.to(DEVICE), labels.to(DEVICE)
preds = model(images).argmax(1)

plt.figure(figsize=(10,2))
for i in range(8):
    plt.subplot(1,8,i+1)
    plt.imshow(images[i].cpu().squeeze(), cmap="gray")
    color = "green" if preds[i]==labels[i] else "red"
    plt.title(f"P:{preds[i].item()}", color=color, fontsize=9)
    plt.axis("off")
plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=12)
plt.tight_layout()
plt.savefig("cnn_sample_predictions.png", dpi=150)
plt.show()
