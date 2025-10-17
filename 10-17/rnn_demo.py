#!/usr/bin/env python3
"""
Character-Level RNN Language Model (Tiny Shakespeare)
-----------------------------------------------------
Trains a small GRU to predict the next character in text.
"""

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import requests, os, time, random, matplotlib.pyplot as plt

# ------------------------------
# 1. Download dataset
# ------------------------------
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
os.makedirs("data", exist_ok=True)
data_path = "data/shakespeare.txt"
if not os.path.exists(data_path):
    open(data_path, "w").write(requests.get(url).text)

text = open(data_path).read()
print(f"Corpus length: {len(text):,} characters")

# Character vocabulary
chars = sorted(list(set(text)))
stoi = {c:i for i,c in enumerate(chars)}
itos = {i:c for c,i in stoi.items()}
vocab_size = len(chars)
print("Vocab size:", vocab_size)

# Encode/decode helpers
def encode(s): return torch.tensor([stoi[c] for c in s], dtype=torch.long)
def decode(t): return ''.join(itos[i.item()] for i in t)

# ------------------------------
# 2. Dataset definition
# ------------------------------
class CharDataset(Dataset):
    def __init__(self, text, block_size=128):
        self.data = encode(text)
        self.block_size = block_size
    def __len__(self): return len(self.data) - self.block_size
    def __getitem__(self, idx):
        chunk = self.data[idx:idx+self.block_size+1]
        return chunk[:-1], chunk[1:]  # input, target

dataset = CharDataset(text)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# ------------------------------
# 3. GRU model
# ------------------------------
class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=256):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 128)
        self.rnn = nn.GRU(128, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x, h=None):
        x = self.embed(x)
        out, h = self.rnn(x, h)
        return self.fc(out), h

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CharRNN(vocab_size).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
criterion = nn.CrossEntropyLoss()

# ------------------------------
# 4. Training loop
# ------------------------------
losses = []
for epoch in range(1):
    model.train()
    running = 0.0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        optimizer.zero_grad()
        logits, _ = model(X)
        loss = criterion(logits.transpose(1,2), Y)
        loss.backward(); optimizer.step()
        running += loss.item()
    losses.append(running/len(loader))
    print(f"Epoch {epoch+1}: loss={losses[-1]:.4f}")

plt.plot(losses); plt.title("Training loss"); plt.show()

# ------------------------------
# 5. Sampling / generation
# ------------------------------
model.eval()
context = torch.tensor([[stoi['T']]], device=device)
h = None
generated = [itos[context.item()]]

for _ in range(400):
    out, h = model(context, h)
    probs = F.softmax(out[:, -1, :], dim=-1)
    context = torch.multinomial(probs, num_samples=1)
    generated.append(itos[context.item()])

print("\nGenerated text sample:\n")
print(''.join(generated))
