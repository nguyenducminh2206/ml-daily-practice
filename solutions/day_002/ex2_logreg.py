import numpy as np

from practice import load

sigmoid = load("day_002", "ex1_sigmoid_bce").sigmoid


class LogisticRegression:
    def __init__(self, lam=0.0, lr=0.5, epochs=2000):
        self.lam, self.lr, self.epochs = lam, lr, epochs
        self.w, self.b = None, 0.0

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.epochs):
            r = sigmoid(X @ self.w + self.b) - y
            self.w -= self.lr * (X.T @ r / n + self.lam * self.w)
            self.b -= self.lr * r.mean()
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
