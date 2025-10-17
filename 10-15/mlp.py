import torch
import torch.nn as nn
import matplotlib.pyplot as plt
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

import networkx as nx
G = nx.DiGraph()
layers = ["Input (784)", "Hidden (256)", "Output (10)"]
for i in range(3): G.add_node(layers[i])
G.add_edges_from([(layers[i], layers[i+1]) for i in range(2)])
pos = nx.spring_layout(G, seed=1)
nx.draw(G, pos, with_labels=True, node_color="skyblue", node_size=3000)
plt.title("MLP Architecture"); plt.show()
