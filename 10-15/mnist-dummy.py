from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch.optim as optim
import torch
import torch.nn as nn
import numpy as np


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x): return self.net(x)

model = SimpleMLP()
print(model)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
train = datasets.MNIST('data', train=True, download=True, transform=transform)
test  = datasets.MNIST('data', train=False, transform=transform)
print("Training samples:", len(train))

img, label = train[0]
plt.imshow(img.squeeze(), cmap='gray')
plt.title(f"Label: {label}")
plt.axis('off'); plt.show()


train_loader = DataLoader(train, batch_size=64, shuffle=True)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(1):
    for X, y in train_loader:
        X = X.view(X.size(0), -1)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward(); optimizer.step()
print("One epoch complete.")

from sklearn.metrics import confusion_matrix
import seaborn as sns

correct, total, y_true, y_pred = 0, 0, [], []
for X, y in DataLoader(test, batch_size=1000):
    X = X.view(X.size(0), -1)
    preds = model(X).argmax(1)
    correct += (preds == y).sum().item()
    total += y.size(0)
    y_true.extend(y.tolist())
    y_pred.extend(preds.tolist())

print(f"Accuracy: {correct/total:.2%}")
sns.heatmap(confusion_matrix(y_true, y_pred), cmap="coolwarm")
plt.title("MNIST Confusion Matrix"); plt.show()
