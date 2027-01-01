import numpy as np


def staged_predict(model, X):
    steps = np.array([t.predict(X) for t in model.trees_])
    return model.init_ + model.lr * np.cumsum(steps, axis=0)


def best_n_trees(model, X_val, y_val):
    curve = np.mean((staged_predict(model, X_val) - y_val) ** 2, axis=1)
    return int(np.argmin(curve)) + 1, curve
