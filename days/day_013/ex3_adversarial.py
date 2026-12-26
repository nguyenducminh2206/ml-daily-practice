"""adversarial_auc(X_train, X_test, seed=0) -> ROC-AUC of a classifier telling train (0) from test (1).
Use sklearn: LogisticRegression on standardized features, StratifiedKFold(5, shuffle=True, random_state=seed),
cross_val_predict(method="predict_proba"). ~0.5 means no detectable shift.
"""
import numpy as np


def adversarial_auc(X_train, X_test, seed=0):
    raise NotImplementedError
