import numpy as np

from practice import load

cross_entropy = load("day_002", "ex3_softmax").cross_entropy


def fit_softmax(X, y, k, lr=0.5, epochs=500):
    W, b = np.zeros((X.shape[1], k)), np.zeros(k)
    for _ in range(epochs):
        _, dZ = cross_entropy(X @ W + b, y)
        W -= lr * X.T @ dZ
        b -= lr * dZ.sum(0)
    return W, b


def predict(X, W, b):
    return np.argmax(X @ W + b, axis=1)
