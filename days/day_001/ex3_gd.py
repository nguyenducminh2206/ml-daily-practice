"""
Exercise 3: Gradient descent for linear regression

fit_gd(X, y, lr=0.1, epochs=200, batch_size=None, seed=0) -> (w, b, history)
  - start from w = zeros, b = 0.0
  - batch_size=None: full-batch GD, one update per epoch
  - batch_size=k: shuffle sample order each epoch with np.random.default_rng(seed)
    (create the rng once, before the loop) and do one update per mini-batch
    (the last batch may be smaller)
  - history: list with the full-data MSE after each epoch (len == epochs)
  - you may import mse_loss_and_grad from your ex2 via:
        from practice import load; mse_loss_and_grad = load("day_001", "ex2_mse_grad").mse_loss_and_grad
    or just rewrite the 3 lines.

Tests use standardized synthetic data, so lr=0.1 converges. They check that you recover
the true weights, that full-batch loss never increases, and that mini-batch also converges.

Hints
  1. Update: w -= lr * dw;  b -= lr * db.
  2. perm = rng.permutation(n); then loop over perm[i:i+batch_size].
  3. Compute the history loss on all of X, after the epoch's updates.
"""
import numpy as np


def fit_gd(X, y, lr=0.1, epochs=200, batch_size=None, seed=0):
    raise NotImplementedError
