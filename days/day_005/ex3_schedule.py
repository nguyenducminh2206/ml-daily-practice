"""a) lr_at(step, base_lr, warmup, total, min_lr=0.0): linear warmup 0 -> base over `warmup` steps
   (lr_at(0) = base/warmup), then cosine decay to min_lr at step == total; constant min_lr after.
b) EarlyStopping(patience, min_delta=0.0): update(val_loss) -> True when to stop; tracks .best and .best_step.
"""
import math


def lr_at(step: int, base_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    raise NotImplementedError


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0):
        raise NotImplementedError

    def update(self, val_loss: float) -> bool:
        raise NotImplementedError
