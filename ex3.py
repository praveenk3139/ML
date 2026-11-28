
import numpy as np

X = np.array([[2, 9], [1, 5], [3, 6]], dtype=float)
y = np.array([[92], [86], [89]], dtype=float)

X = X / np.amax(X, axis=0)
y = y / 100

class NN:
    def __init__(self):
        self.W1 = np.random.randn(2, 3)
        self.W2 = np.random.randn(3, 1)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, X):
        self.h = self.sigmoid(np.dot(X, self.W1))
        return self.sigmoid(np.dot(self.h, self.W2))

    def train(self, X, y):
        for _ in range(10000):
            o = self.forward(X)
            e = y - o
            d2 = e * o * (1 - o)
            d1 = d2.dot(self.W2.T) * self.h * (1 - self.h)
            self.W2 += self.h.T.dot(d2) * 0.1
            self.W1 += X.T.dot(d1) * 0.1

n = NN()
print("Before:", n.forward(X))
n.train(X, y)
print("After:", n.forward(X))
