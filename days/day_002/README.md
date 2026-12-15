# Day 002: Logistic and softmax regression

NumPy only, vectorized. `X (n, d)`, `y (n,)` ints, `W (d, k)`.

1. `ex1_sigmoid_bce.py`: stable sigmoid + binary cross-entropy from logits
2. `ex2_logreg.py`: logistic regression with L2, trained by GD
3. `ex3_softmax.py`: stable softmax + cross-entropy loss and gradient
4. `ex4_softmax_reg.py`: multiclass softmax regression

`pytest days/day_002 [-k ex2]`
