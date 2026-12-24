import math

import numpy as np


def disagreement(y, pa, pb):
    ca, cb = pa == y, pb == y
    return int(np.sum(~ca & cb)), int(np.sum(ca & ~cb))


def mcnemar_exact(n01, n10):
    n, k = n01 + n10, min(n01, n10)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)  # only discordant pairs carry information
