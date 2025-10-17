import matplotlib.pyplot as plt
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y_and = np.array([0,0,0,1])
plt.scatter(X[:,0], X[:,1], c=y_and, cmap='cool')
plt.title("AND Function: Linearly Separable")
plt.show()
