import numpy as np

from practice import load

cross_entropy = load("day_002", "ex3_softmax").cross_entropy
Adam = load("day_004", "ex2_optimizers").Adam


def loss_grad(X, y, W, b, lam):
    loss, dZ = cross_entropy(X @ W + b, y)
    return loss + lam / 2 * np.sum(W ** 2), X.T @ dZ + lam * W, dZ.sum(0)


def fit(X, y, k, lam, lr=0.05, steps=3000):
    d = X.shape[1]
    theta, opt = np.zeros(d * k + k), Adam(lr)  # flatten so one optimizer handles W and b
    for _ in range(steps):
        _, dW, db = loss_grad(X, y, theta[:-k].reshape(d, k), theta[-k:], lam)
        theta = opt.step(theta, np.concatenate([dW.ravel(), db]))
    return theta[:-k].reshape(d, k), theta[-k:]
