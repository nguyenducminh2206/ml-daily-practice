import numpy as np


def isotonic_fit(x, y, w=None):
    w = np.ones_like(y, dtype=float) if w is None else np.asarray(w, float)
    order = np.argsort(x, kind="mergesort")
    xs, ys, ws = x[order], y[order], w[order]
    # pool ties in x first
    ux, start = np.unique(xs, return_index=True)
    sw = np.add.reduceat(ws, start)
    swy = np.add.reduceat(ws * ys, start)
    sizes = np.diff(np.r_[start, len(xs)])
    stack = []  # blocks: [sum_wy, sum_w, n_points]
    for a, b, c in zip(swy, sw, sizes):
        stack.append([a, b, c])
        while len(stack) > 1 and stack[-2][0] / stack[-2][1] >= stack[-1][0] / stack[-1][1]:
            a2, b2, c2 = stack.pop()  # merge violating neighbours
            stack[-1][0] += a2
            stack[-1][1] += b2
            stack[-1][2] += c2
    fitted_sorted = np.repeat([a / b for a, b, _ in stack], [c for *_, c in stack])
    out = np.empty_like(fitted_sorted)
    out[order] = fitted_sorted
    return out
