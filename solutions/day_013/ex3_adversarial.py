import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def adversarial_auc(X_train, X_test, seed=0):
    X = np.vstack([X_train, X_test])
    is_test = np.r_[np.zeros(len(X_train)), np.ones(len(X_test))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), X, is_test,
                          cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(is_test, p))
