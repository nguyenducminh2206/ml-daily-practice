import numpy as np

from practice import load

mse_loss_and_grad = load("day_001", "ex2_mse_grad").mse_loss_and_grad


def fit_gd(X, y, lr=0.1, epochs=200, batch_size=None, seed=0):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        if batch_size is None:
            _, dw, db = mse_loss_and_grad(X, y, w, b)
            w -= lr * dw
            b -= lr * db
        else:
            perm = rng.permutation(n)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                _, dw, db = mse_loss_and_grad(X[idx], y[idx], w, b)
                w -= lr * dw
                b -= lr * db
        history.append(mse_loss_and_grad(X, y, w, b)[0])
    return w, b, history

# Mini-batch noise means the loss isn't monotone; that noise also helps escape bad regions in DL.
