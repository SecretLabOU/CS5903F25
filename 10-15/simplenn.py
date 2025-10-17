import torch
import torch.nn as nn

x = torch.tensor([[0.5, -1.2, 3.3]])
W = torch.randn(1, 3)
b = torch.randn(1)
y = torch.sigmoid(W @ x.T + b)
print("Output:", y)
