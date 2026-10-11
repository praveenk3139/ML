
import numpy as np

X = np.array([[2, 9], [1, 5], [3, 6]], float)
y = np.array([[92], [86], [89]], float)

X = X / X.max(axis=0)
y = y / 100

class Neural_Network:
    def __init__(self):
        self.W1 = np.random.randn(2, 3)
        self.W2 = np.random.randn(3, 1)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, X):
        self.z2 = self.sigmoid(X @ self.W1)
        return self.sigmoid(self.z2 @ self.W2)

    def train(self, X, y):
        o = self.forward(X)
        d = (y - o) * o * (1 - o)
        h = (d @ self.W2.T) * self.z2 * (1 - self.z2)
        self.W2 += self.z2.T @ d
        self.W1 += X.T @ h

NN = Neural_Network()
print("Input:\n", X)
print("Actual Output:\n", y)
print("Predicted Output:\n", NN.forward(X))
print("Loss:", np.mean((y - NN.forward(X)) ** 2))
NN.train(X, y)
