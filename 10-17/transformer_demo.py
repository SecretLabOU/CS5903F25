#!/usr/bin/env python3
"""
Mini-Transformer Language Model (Tiny Shakespeare)
--------------------------------------------------
Character-level next-token prediction using nn.TransformerEncoder.
"""

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import requests, os, matplotlib.pyplot as plt, time

# ------------------------------
# 1. Download dataset
# ------------------------------
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
os.makedirs("data", exist_ok=True)
data_path = "data/shakespeare.txt"
if not os.path.exists(data_path):
    open(data_path, "w").write(requests.get(url).text)

text = open(data_path).read()
chars = sorted(list(set(text)))
stoi = {c:i for i,c in enumerate(chars)}
itos = {i:c for c,i in stoi.items()}
vocab_size = len(chars)
print("Vocab size:", vocab_size)

def encode(s): return torch.tensor([stoi[c] for c in s], dtype=torch.long)
def decode(t): return ''.join(itos[i.item()] for i in t)

# ------------------------------
# 2. Dataset
# ------------------------------
block_size = 128
class CharDataset(Dataset):
    def __init__(self, text):
        self.data = encode(text)
    def __len__(self): return len(self.data) - block_size
    def __getitem__(self, idx):
        chunk = self.data[idx:idx+block_size+1]
        return chunk[:-1], chunk[1:]

loader = DataLoader(CharDataset(text), batch_size=64, shuffle=True)

# ------------------------------
# 3. Model definition
# ------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, nhead=4, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim)
        self.pos = PositionalEncoding(emb_dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=nhead, dim_feedforward=512, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.fc = nn.Linear(emb_dim, vocab_size)
    def forward(self, x):
        x = self.embed(x)
        x = self.pos(x)
        x = self.encoder(x)
        return self.fc(x)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyTransformer(vocab_size).to(device)
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
criterion = nn.CrossEntropyLoss()

# ------------------------------
# 4. Training
# ------------------------------
losses = []
for epoch in range(1):
    model.train()
    running = 0.0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        opt.zero_grad()
        logits = model(X)
        loss = criterion(logits.transpose(1,2), Y)
        loss.backward()
        opt.step()
        running += loss.item()
    losses.append(running/len(loader))
    print(f"Epoch {epoch+1}: loss={losses[-1]:.4f}")

plt.plot(losses); plt.title("Transformer training loss"); plt.show()

# ------------------------------
# 5. Text generation
# ------------------------------
model.eval()
context = torch.tensor([[stoi['T']]], device=device)
generated = [itos[context.item()]]

for _ in range(400):
    logits = model(context)
    probs = F.softmax(logits[:, -1, :], dim=-1)
    next_char = torch.multinomial(probs, num_samples=1)
    context = torch.cat([context, next_char], dim=1)
    generated.append(itos[next_char.item()])

print("\nGenerated text sample:\n")
print(''.join(generated))
