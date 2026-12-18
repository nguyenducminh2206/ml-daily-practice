import math


def lr_at(step, base_lr, warmup, total, min_lr=0.0):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    t = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_step, self.step, self.bad = math.inf, -1, -1, 0

    def update(self, val_loss):
        self.step += 1
        if val_loss < self.best - self.min_delta:
            self.best, self.best_step, self.bad = val_loss, self.step, 0
        else:
            self.bad += 1
        return self.bad >= self.patience
