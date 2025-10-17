import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Generate input range
x = torch.linspace(-5, 5, 200)

# Compute activations
acts = {
    "ReLU": F.relu(x),
    "Sigmoid": torch.sigmoid(x),
    "Tanh": torch.tanh(x),
    "GELU": F.gelu(x)
}

# Plot
plt.figure(figsize=(6,4))
for name, y in acts.items():
    plt.plot(x, y, label=name)
plt.legend()
plt.title("Activation Functions")
plt.grid(True)
plt.show()
