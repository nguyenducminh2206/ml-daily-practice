# Day 010: Cross-validation without leakage

NumPy only. Splits return lists of `(train_idx, val_idx)` int arrays.

1. `ex1_stratified.py`: stratified k-fold
2. `ex2_group.py`: group k-fold (no group in two folds, balanced sizes)
3. `ex3_leakage.py`: feature selection inside vs outside CV, on pure noise

`pytest days/day_010 [-k ex3]`
